# -*- coding: utf-8 -*-
'''
@File    :   GroupedAttention.py
@Time    :   2025/12/10 16:10:43
@Author  :   Jintong Sun
@email :   220253061@seu.edu.cn
'''



import torch
import torch.nn as nn
from typing import Optional
import torch.nn.functional as F

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
):
    # 扩展key和value以匹配query的头数
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    # 计算注意力分数
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    
    # 应用注意力掩码
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    # 应用softmax获取注意力权重
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    
    # 应用dropout
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
    
    # 计算输出
    attn_output = torch.matmul(attn_weights, value_states)
    
    # 调整输出形状
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights



class MixtralAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, hidden_size: int, num_attention_heads: int, num_key_value_heads: int):
        super().__init__()
        self.head_dim = hidden_size // num_attention_heads
        self.num_key_value_groups = num_attention_heads // num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = 0.1
        self.is_causal = True
        self.q_proj = nn.Linear(hidden_size, num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * self.head_dim, hidden_size, bias=False)
    
    @staticmethod
    def create_rotary_embeddings(seq_len, head_dim, dtype, device):
        position = torch.arange(seq_len, dtype=dtype, device=device)
        # 创建正确的频率
        freqs = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim)).to(position)
        freqs = torch.outer(position, freqs)
        # 扩展为完整的维度
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        return cos.view(1, 1, *cos.shape), sin.view(1, 1, *sin.shape)

    def forward(
        self,
        hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        
        if attention_mask is None:
            attention_mask = self.create_causal_mask(seq_len=hidden_states.shape[-2], device=hidden_states.device)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # 线性投影
        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # 应用旋转位置编码
        position_embeddings = self.create_rotary_embeddings(seq_len=hidden_states.shape[-2], head_dim=self.head_dim, device=hidden_states.device, dtype=hidden_states.dtype)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # 使用eager注意力实现
        attn_output, attn_weights = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
        )

        # 重塑并应用输出投影
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights
    
    def create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create causal mask used for self-attention."""
        mask = torch.full((1, 1, seq_len, seq_len), float("-inf")).to(device)
        mask = torch.triu(mask, diagonal=1)
        return mask
