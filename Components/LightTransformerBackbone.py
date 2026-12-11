# -*- coding: utf-8 -*-
'''
@File    :   LightTransformerBackbone.py
@Time    :   2025/12/10 16:10:53
@Author  :   Jintong Sun
@email :   220253061@seu.edu.cn
'''



import torch
import torch.nn as nn
from .GroupedAttention import MixtralAttention
from .MoE import MixtralSparseMoeBlock
from .LitHUE import create_causal_mask

class LightTransformerLayer(nn.Module):
    def __init__(
        self,
        model_dim: int,
        ff_dim: int,
        num_experts: int,
        top_k: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        router_jitter_noise: float = 0.0,
        full_attention: bool = False,
    ):
        super().__init__()
        self.num_attention_heads: int = num_attention_heads
        self.full_attention = full_attention
        self.self_attn: MixtralAttention = MixtralAttention(
            hidden_size=model_dim,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
        )
        self.attn_norm = nn.RMSNorm(model_dim, eps=1e-5)
        self.moe_block = MixtralSparseMoeBlock(
            hidden_dim=model_dim,
            ffn_dim=ff_dim,
            num_experts=num_experts,
            top_k=top_k,
            router_jitter_noise=router_jitter_noise,
        )
        self.ffn_norm = nn.RMSNorm(model_dim, eps=1e-5)

    @staticmethod
    def create_combined_causal_mask(
        num_heads: int,
        seq_len: int,
    ) -> torch.Tensor:
        """
        为多头注意力机制生成一个组合掩码张量。

        该函数创建的掩码将应用于不同的注意力头：
        - 大部分的头使用“相邻token掩码”，即每个token只能关注自身和前一个token。
        - 最后1的头使用标准的“因果掩码”，即每个token可以关注自身和所有在它之前的token。

        参数:
            num_heads (int): 注意力头的总数。
            seq_len (int): 序列长度。
        返回:
            torch.Tensor: 一个形状为 [1, num_heads, seq_len, seq_len] 的组合注意力掩码。
        """

        # 1. 第一个掩码：每个token只能看到自身以及自身前一个
        mask1 = torch.full((seq_len, seq_len), float("-inf"))

        # 使用 fill_diagonal_ 设置主对角线为 0 (更高效、更清晰)
        mask1.fill_diagonal_(0)

        # 使用高级索引设置次对角线为 0 (正确且清晰)
        if seq_len > 1:
            rows = torch.arange(1, seq_len)
            cols = torch.arange(0, seq_len - 1)
            mask1[rows, cols] = 0

        # 扩展到多头维度
        mask1 = mask1.unsqueeze(0).expand(1, num_heads - 1, seq_len, seq_len)

        # 2. 第二个掩码：正常的因果掩码
        # 创建一个标准的下三角掩码
        mask2 = torch.full((seq_len, seq_len), float("-inf"))
        mask2 = torch.triu(mask2, diagonal=1)  # diagonal=1 使得主对角线也为0

        # 扩展到多头维度
        mask2 = mask2.unsqueeze(0).expand(1, 1, seq_len, seq_len)

        # 3. 将两个掩码沿头的维度拼接起来
        combined_mask = torch.cat([mask1, mask2], dim=1)

        return combined_mask

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Self-Attention
        _, seq_len, _ = hidden_states.shape
        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
        if self.full_attention is False:
            attn_mask = self.create_combined_causal_mask(
                self.num_attention_heads, seq_len
            ).to(hidden_states)
        else:
            attn_mask = create_causal_mask(seq_len).unsqueeze(0).unsqueeze(0).to(hidden_states)
        attn_output, _ = self.self_attn(hidden_states, attn_mask)
        hidden_states = residual + attn_output

        # MoE Block
        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states, router_logits = self.moe_block(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, router_logits


class LightTransformerBackbone(nn.Module):
    def __init__(
        self,
        num_layers: int,
        model_dim: int,
        ff_dim: int,
        num_experts: int,
        top_k: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        router_jitter_noise: float = 0.0,
        full_attention: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                LightTransformerLayer(
                    model_dim=model_dim,
                    ff_dim=ff_dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    num_attention_heads=num_attention_heads,
                    num_key_value_heads=num_key_value_heads,
                    router_jitter_noise=router_jitter_noise,
                    full_attention=full_attention
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        all_router_logits = []
        for layer in self.layers:
            hidden_states, router_logits = layer(hidden_states)
            all_router_logits.append(router_logits)

        return hidden_states, all_router_logits
