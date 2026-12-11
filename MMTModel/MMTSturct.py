# -*- coding: utf-8 -*-
'''
@File    :   MMTSturct.py
@Time    :   2025/12/10 23:35:26
@Author  :   Jintong Sun
@email :   220253061@seu.edu.cn
'''



import torch.nn as nn
from Components import LightTransformerBackbone, LitHue
from .Config import ModelConfig



class MixedAttentionMoEModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = LitHue(
            input_channels=4,
            patch_len=config.patch_len,
            pri_dim=config.pri_dim,
            mhpt_config=config._mhpt_config,
            token_mask_rate=config.token_mask_rate,
        )
        self.backbone = LightTransformerBackbone(
            num_layers=config.num_layers,
            model_dim=config.model_dim,
            ff_dim=config.ff_dim,
            num_experts=config.num_experts,
            top_k=config.top_k,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
        )
        self.decoder = nn.Linear(
            config.model_dim,
            config.pred_len,
            bias=False
        )
    
    def forward(self, x):
        x_encoder = self.encoder(x)
        x_backnone, moe_logits = self.backbone(x_encoder)
        x_out = self.decoder(x_backnone)
        x_out = x_out.reshape(x_out.shape[0], -1)
        return x_out, moe_logits

    
