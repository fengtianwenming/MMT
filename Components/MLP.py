# -*- coding: utf-8 -*-
'''
@File    :   MLP.py
@Time    :   2025/12/10 16:11:14
@Author  :   Jintong Sun
@email :   220253061@seu.edu.cn
'''



import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, out_dim: int | None = None) -> None:
        super().__init__()
        if out_dim is None:
            out_dim = dim
        self.linear1 = nn.Linear(dim, hidden_dim)
        self.linear2 = nn.Linear(dim, hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, out_dim)
        self.active = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.active(self.linear1(x)) * self.linear2(x)
        x = self.linear3(x)
        return x