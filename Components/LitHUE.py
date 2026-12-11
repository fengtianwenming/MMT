# -*- coding: utf-8 -*-
'''
@File    :   LitHUE.py
@Time    :   2025/12/10 16:11:01
@Author  :   Jintong Sun
@email :   220253061@seu.edu.cn
'''



from pydantic import BaseModel, Field, model_validator
import torch
import torch.nn as nn
import warnings
from .MLP import MLP
from .GroupedAttention import MixtralAttention

class DimConvertBlock(nn.Module):
    def __init__(self, in_dim:int, out_dim:int, hidden_dim:int|None = None, factor:int|None = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim =  out_dim
        self.out_dim = out_dim
        self.norm = nn.RMSNorm(out_dim)

        if factor is None:
            self.lossy_projection = False
        else:
            self.factor = factor
            self.lossy_projection = ((out_dim / in_dim) < factor)

        if self.lossy_projection is False:
            self.mlp = MLP( out_dim, hidden_dim, out_dim)
        else:
            warnings.warn(f'Lossy projection is True, in the module {self.__class__.__name__}.')
            self.mlp = MLP( self.factor * in_dim, hidden_dim, out_dim)

    def forward(self, x: torch.Tensor):
        # x shape: (batch, seq_len, in_dim)
        batch_size, seq_len, in_dim = x.shape
        if self.lossy_projection is False:
            x = x.reshape(batch_size, -1, self.out_dim)
            x = self.norm(self.mlp(x)) + x
        else:
            assert seq_len % self.factor == 0, f'The seq_len {seq_len} is not divisible by {self.factor}.'
            x = x.reshape(batch_size, seq_len // self.factor, in_dim * self.factor)
            x = self.norm(self.mlp(x))

        return x

class PatchingTokenConversionModule(nn.Module):
    def __init__(
        self,
        input_channels: int,
        patch_len: int,
        out_dim: int,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.input_channels = input_channels
        self.patch_len = patch_len
        self.module_list = nn.ModuleList()
        for _ in range(self.input_channels):
            self.module_list.append(
                MLP(patch_len, out_dim, out_dim)
                )
        
    def normlize(self, x: torch.Tensor):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return (x - mean) / (std + 1e-8)

    def forward(self, x: torch.Tensor):
        # x [batch_size, seq_len, var_num]
        batch_size, _, var_num = x.shape
        if var_num != self.input_channels:
            raise ValueError("var_num != self.input_channels")
        x_list = []
        for idx in range(var_num):
            var_patch = x[:, :, idx].reshape(-1, 1, self.patch_len)
            module = self.module_list[idx]
            var_encoding = module(var_patch)
            x_list.append((var_encoding).reshape(batch_size, -1, self.out_dim))
        # item:[batch_size, patch_num, pri_dim] for item in x_list
        x = torch.stack(x_list, dim=2)
        x = x.reshape(batch_size, -1, self.out_dim)
        return x

def create_causal_mask(seq_len: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """
    生成用于 Transformer 解码器的下三角因果掩码矩阵。

    Args:
        seq_len (int): 输入序列的长度
        device (torch.device): 张量所在的设备，默认为 CPU

    Returns:
        Tensor: 形状为 (seq_len, seq_len) 的下三角掩码矩阵，
                其中上三角部分为 -inf，下三角部分为 0

    Raises:
        ValueError: 如果 seq_len 小于或等于 0
    """
    if seq_len <= 0:
        raise ValueError("Sequence length must be positive")

    # 创建 seq_len x seq_len 的下三角矩阵
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device) * float('-inf'), diagonal=1)
    
    return mask

class HeterogeneousTransformerLayer(nn.Module):
    def __init__(self, model_dim:int, ff_dim:int, num_attention_heads: int, num_key_value_heads: int, final_token_nums:int = 8, full_attention:bool = False) -> None:
        super().__init__()
        self.self_attn:MixtralAttention = MixtralAttention(
            hidden_size=model_dim,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads
        )
        self.attn_norm = nn.RMSNorm(model_dim, eps=1e-5)
        self.attn_dropout = nn.Dropout(0.1)
        self.base_expert = MLP(model_dim, ff_dim, model_dim)
        self.ffn_norm = nn.RMSNorm(model_dim, eps=1e-5)
        self.ffn_dropout = nn.Dropout(0.1)
        self.final_token_nums:int = final_token_nums
        self.full_attention = full_attention
    def group_attetnion_mask(self, length: int, device) -> torch.Tensor:
        """Create grouped causal mask used for self-attention."""
        group_size = length // self.final_token_nums
        group_mask = torch.ones(length, length).to(device)  # 初始全为 1（屏蔽）
        
        for i in range(self.final_token_nums):
            start_idx = i * group_size
            end_idx = min((i + 1) * group_size, length)
            group_mask[start_idx:end_idx, start_idx:end_idx] = 0  # 0 表示允许关注

        group_mask = group_mask.masked_fill(group_mask == 1, float("-inf"))  # 屏蔽 1 的位置
        return group_mask.unsqueeze(0).unsqueeze(0)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Self-Attention
        residual = hidden_states
        if self.full_attention is False:
            group_mask = self.group_attetnion_mask(hidden_states.shape[-2], hidden_states.device)
        else:
            group_mask = create_causal_mask(hidden_states.shape[-2], hidden_states.device).unsqueeze(0).unsqueeze(0).to(hidden_states)

        attn_output, _ = self.self_attn(
            hidden_states, attention_mask=group_mask
        )
        hidden_states = residual + self.attn_dropout(attn_output)
        hidden_states = self.attn_norm(hidden_states)


        # MoE Block
        residual = hidden_states
        base_hidden_states = self.base_expert(hidden_states)
        hidden_states = residual + self.ffn_dropout(base_hidden_states)
        hidden_states = self.ffn_norm(hidden_states)

        return hidden_states


class MultilayerHeterogeneousPoolingTransformer(nn.Module):
    def __init__(self, num_stages, layers_per_stage, dims, nheads, dim_feedforwards, factors, final_token_nums:int = 8, dropout=0.1, full_attention:bool = False):
        super().__init__()
        assert num_stages == len(layers_per_stage) == len(dims) == len(nheads) == len(dim_feedforwards) == (len(factors) + 1)
        assert all(d > 0 for d in dims)

        self.stages = nn.ModuleList()
        self.dim_convert_blocks = nn.ModuleList()
        self.full_attention = full_attention
        for i in range(num_stages):
            stage_layers = nn.ModuleList()
            # 1. 添加该阶段的 Transformer 层
            stage_dim = dims[i]
            for _ in range(layers_per_stage[i]):
                stage_layers.append(
                    HeterogeneousTransformerLayer(
                        model_dim=stage_dim,
                        ff_dim=dim_feedforwards[i],
                        num_attention_heads=nheads[i],
                        num_key_value_heads=nheads[i],
                        final_token_nums=final_token_nums,
                        full_attention=full_attention
                        )
                    )
            self.stages.append(stage_layers)

            # 2. 如果不是最后一个阶段，添加下采样和维度提升模块
            if i < num_stages - 1:
                next_dim = dims[i+1] # 获取下一阶段的维度
                downsample_layer = DimConvertBlock(stage_dim, next_dim, factor=factors[i])
                self.dim_convert_blocks.append(downsample_layer)
    def forward(self, x):
        for i, stage_module in enumerate(self.stages):
            if isinstance(stage_module, nn.ModuleList):
                for layer in stage_module:
                    x = layer(x)
            if i < len(self.dim_convert_blocks):
                x = self.dim_convert_blocks[i](x)
        
        return x


class MHPTConfig(BaseModel):
    num_stages: int
    layers_per_stage: list[int]
    dims: list[int]
    nheads: list[int]
    dim_feedforwards: list[int]
    factors: list[int]|list[None]|None = Field(default=None)
    final_token_nums: int = Field(8, gt=0)
    
    @model_validator(mode="after")
    def check_self(self):
        if self.num_stages == len(self.layers_per_stage) == len(self.dims) == len(self.nheads) == len(self.dim_feedforwards) is False:
            raise ValueError("num_stages must be equal to the length of layers_per_stage, dims, nheads, and dim_feedforwards")
        if self.factors is None:
            self.factors = [None] * self.num_stages
        return self

            

class LitHue(nn.Module):
    def __init__(self, input_channels:int, patch_len:int, pri_dim:int, mhpt_config:MHPTConfig, token_mask_rate: float = 0.1, full_attention:bool = False) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.patch_len = patch_len
        self.pri_dim = pri_dim
        self.mhpt_config = mhpt_config
        self.token_mask_rate = token_mask_rate
        assert pri_dim == self.mhpt_config.dims[0]

        self.ptcm = PatchingTokenConversionModule(input_channels, patch_len, pri_dim)
        self.mhpt = MultilayerHeterogeneousPoolingTransformer(**self.mhpt_config.__dict__, full_attention = full_attention)
        self.non_embedding = nn.Parameter(torch.randn(pri_dim))
    
    def forward(self, x: torch.Tensor, token_mask:torch.Tensor|None = None) -> torch.Tensor:
        x = self.ptcm(x)
        if self.training:
            mask = torch.rand(x.shape[0], x.shape[1]) < self.token_mask_rate  if token_mask is None else token_mask
            x[mask] = self.non_embedding.to(x)
        x = self.mhpt(x)
        return x
