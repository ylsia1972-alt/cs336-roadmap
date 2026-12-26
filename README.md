# CS336 学习仓库

这里保存 CS336（Language Modeling from Scratch）学习路线、环境验证脚本与后续作业代码。

## 当前内容

- `verify_bf16.py`：在 WSL2 Ubuntu + PyTorch cu128 环境下验证 CUDA 与 bf16 小训练。
- `.gitignore`：忽略虚拟环境与 Python 缓存。

## 验证环境

- WSL2 Ubuntu
- Python 3.14.4
- PyTorch 2.11.0+cu128
- CUDA 12.8
- GPU：NVIDIA GeForce RTX 5060 Laptop GPU

## 运行

```bash
python verify_bf16.py
```
