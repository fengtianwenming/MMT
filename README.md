# MMT Model

MMT 是用于光伏功率预测的 PyTorch 模型。本仓库提供模型结构、`tiny` 至 `xl` 的尺寸预设，以及 Lightning 训练入口。数据准备由调用方负责。

## 环境

使用 Python 3.13 和 [uv](https://docs.astral.sh/uv/)。安装依赖和运行下方示例时，请在仓库根目录执行。

```bash
uv sync --locked
```

Linux 和 Windows 使用 PyTorch 2.7.1 的 CUDA 12.8 构建。下方示例也可在 CPU 上运行。

## 模型与输入

模型由按通道进行的 Patch 编码、四阶段分层 Transformer、带有稀疏 MoE 的 Transformer 主干和线性输出头组成。

以下以默认配置为例。对于窗口起点 `i`，切片右端不包含。

| 张量 | 形状 | 对应时间点 |
| --- | --- | --- |
| `x[..., 0]` | `[B, 768]` | 历史功率 `[i, i+768)` |
| `x[..., 1:]` | `[B, 768, 3]` | 辐照、相对湿度、温度 `[i+96, i+864)` |
| `y` | `[B, 768]` | 目标功率 `[i+96, i+864)` |
| `mask`（可选） | `[B, 768]` | 与 `y` 对齐的验证掩码 |

输出的最后 96 步对应历史功率窗口结束后的预测区间。实际预测需要覆盖该区间的气象预报。输入和标签应使用浮点张量，并采用与训练时一致的数值尺度。

可用随机张量验证模型前向。

```python
import torch

from MMTModel import MixedAttentionMoEModel, config_tiny

model = MixedAttentionMoEModel(config_tiny).eval()
x = torch.randn(1, 768, 4)

with torch.inference_mode():
    prediction, router_logits = model(x)

forecast = prediction[:, -config_tiny.pred_len:]
print(forecast.shape)  # torch.Size([1, 96])
```

## 训练

训练入口接收已准备好的 PyTorch `DataLoader`。每个批次可以是 `(x, y)` 或 `(x, y, mask)`。训练使用完整的 `y`，掩码用于验证。下面的随机数据仅用于验证接口。

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

from MMTModel import train

dataset = TensorDataset(torch.randn(2, 768, 4), torch.randn(2, 768))
train_loader = DataLoader(dataset, batch_size=2, shuffle=True)
model = train(train_loader, precision="32-true")
```

默认使用 `tiny`，训练 1 个 epoch，随机种子为 `42`，训练精度为 `16-mixed`。AdamW 学习率为 `5e-5`，采用余弦退火。批量大小由加载器设置，原训练配置使用 128。

训练损失为完整输出的 Smooth L1 损失加上权重为 `0.03` 的 MoE 负载均衡损失。可传入验证加载器，计算最后 96 步的 MAE 和 MSE。提供掩码时，掩去的位置按零误差计入平均值。传入 `checkpoint_path` 可以保存训练后的权重，之后可用 `MMTAutoModel.load_from_checkpoint(path, map_location="cpu")` 加载。
