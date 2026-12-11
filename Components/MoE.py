# -*- coding: utf-8 -*-
'''
@File    :   MoE.py
@Time    :   2025/12/10 16:11:22
@Author  :   Jintong Sun
@email :   220253061@seu.edu.cn
'''


import torch
import torch.nn as nn
from typing import Optional, Callable, Unpack, Union, Tuple
import torch.nn.functional as F
from .MLP import MLP

def load_balancing_loss_func(
    gate_logits: Union[torch.Tensor, list[torch.Tensor], Tuple[torch.Tensor, ...], None],
    num_experts: Optional[int] = None,
    top_k: int = 2,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # 1) 早返回安全处理
    if gate_logits is None or not isinstance(gate_logits, (torch.Tensor, list, tuple)):
        # 返回在 CPU 上的 0 张量，或根据 attention_mask 设备返回
        device = None
        if isinstance(gate_logits, torch.Tensor):
            device = gate_logits.device
        elif attention_mask is not None:
            device = attention_mask.device
        return torch.tensor(0.0, device=device if device is not None else torch.device("cpu"))

    # 2) 统一拼接为 [N_tokens_total, num_experts]
    if isinstance(gate_logits, torch.Tensor):
        concatenated_gate_logits = gate_logits
        num_experts = num_experts or gate_logits.shape[-1]
        num_layers = 1
    else:
        num_layers = len(gate_logits)
        assert num_layers > 0
        num_experts = num_experts or gate_logits[0].shape[-1]
        concatenated_gate_logits = torch.cat(list(gate_logits), dim=0)

    device = concatenated_gate_logits.device

    # 3) 校验 top_k
    if not (1 <= top_k <= num_experts):
        top_k = max(1, min(top_k, num_experts))

    # 4) 先构造有效 token 的布尔掩码（多层需重复）
    if attention_mask is not None:
        flat_mask = attention_mask.view(-1).to(device=device, dtype=torch.bool)
        if num_layers > 1:
            flat_mask = flat_mask.repeat(num_layers)
        # 在 softmax/top-k 之前应用掩码
        valid_logits = concatenated_gate_logits[flat_mask]
    else:
        valid_logits = concatenated_gate_logits

    if valid_logits.numel() == 0:
        return torch.tensor(0.0, device=device)

    # valid_logits: [N_valid, num_experts]
    probs_full = F.softmax(valid_logits, dim=-1)                 # [N_valid, E]

    # 1) 平均路由概率（按论文定义，未截断）
    router_prob_per_expert = probs_full.mean(dim=0)              # [E]

    # 2) 用 top-k 做分配统计
    routing_weights, selected_experts = torch.topk(probs_full, k=top_k, dim=-1)
    expert_mask = F.one_hot(selected_experts, num_classes=num_experts).sum(dim=1)  # [N_valid, E]
    tokens_per_expert = expert_mask.float().mean(dim=0) / float(top_k)            # [E], 和为 1

    # 3) 负载均衡损失
    loss = num_experts * torch.sum(tokens_per_expert * router_prob_per_expert)
    return loss


class MixtralSparseMoeBlock(nn.Module):

    def __init__(self, hidden_dim, ffn_dim, num_experts, top_k, router_jitter_noise=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.num_experts = num_experts
        self.top_k = top_k

        # gating
        self.gate = nn.Linear(self.hidden_dim, self.num_experts, bias=False)

        self.experts = nn.ModuleList([MLP(dim=self.hidden_dim, hidden_dim=self.ffn_dim) for _ in range(self.num_experts)])

        # Jitter parameters
        self.jitter_noise = router_jitter_noise

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """ """
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        if self.training and self.jitter_noise > 0:
            hidden_states *= torch.empty_like(hidden_states).uniform_(1.0 - self.jitter_noise, 1.0 + self.jitter_noise)
        hidden_states = hidden_states.view(-1, hidden_dim)
        # router_logits: (batch * sequence_length, n_experts)
        router_logits = self.gate(hidden_states)

        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        # we cast back to the input dtype
        routing_weights = routing_weights.to(hidden_states.dtype)

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
        )

        # One hot encode the selected experts to create an expert mask
        # this will be used to easily index which expert is going to be sollicitated
        expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

        expert_hitted = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hitted:
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
            # Index the correct hidden states and compute the expert hidden state for
            # the current expert. We need to make sure to multiply the output hidden
            # states by `routing_weights` on the corresponding tokens (top-1 and top-2)
            current_state = hidden_states[top_x]
            current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]

            # However `index_add_` only support torch tensors for indexing so we'll use
            # the `top_x` tensor here.
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))
        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states, router_logits


    

        
