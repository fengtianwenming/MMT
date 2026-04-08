# MMT Project

这是一个基于 Transformer 架构的多变量时间序列预测项目，主要用于光伏功率预测。项目目前处于开发阶段，支持多种模型规模配置以及灵活的数据加载方式。

## 📋 目录 (Contents)
- [项目简介](#项目简介)
- [环境要求](#环境要求)
- [快速开始](#快速开始)

## <a id="项目简介"></a>🚀 项目简介 (Introduction)

MMT (Multi-Head Patch Transformer / Multi-modal Transformer) 是一个用于时间序列预测的深度学习模型。它专为处理包含光伏功率、气象数据（如辐射、温度、湿度）在内的多变量时间序列数据而设计。

**主要特性：**
*   **多模态输入支持**：能够同时处理功率序列及相关的气象协变量。
*   **灵活的 Patch 机制**：采用 Patch 处理方式捕获局部特征（Patch Length = 24）。
*   **多尺度模型**：内置 `tiny`, `lit`, `std`, `l`, `xl` 等多种不同规模的模型配置，适应不同的算力环境。
*   **基于 Lightning**：利用 PyTorch Lightning 框架，简化训练、验证和测试流程。

## <a id="环境要求"></a>🛠️ 环境要求 (Requirements)

本项目使用 `uv` 作为包管理工具。

**核心依赖：**
*   Python >= 3.13
*   Torch >= 2.7.1
*   Lightning == 2.5.2
*   Pandas, Numpy, Matplotlib
*   Pydantic (用于配置管理)

**安装步骤：**

确保已安装 `uv`，然后在项目根目录下运行：

```bash
uv sync
```

这将自动安装 `pyproject.toml` 中定义的所有依赖项并创建虚拟环境。
