import torch
print("CUDA 可用:", torch.cuda.is_available())  # 必须输出 True
print("PyTorch 绑定 CUDA 版本:", torch.version.cuda)  # 必须输出 12.8