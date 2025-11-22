import torch
import torchvision.models as models

device = torch.device("cuda")

class bio_pre_process(torch.nn.Module):
    def __init__(self,device,learning=False,**p):
        self.red_green_suppress = torch.tensor([[ # 权重数值遵循高斯衰减分布
            # 第一通道：红色抑制/绿色增强
            [[0,        0,        -0.0625,  0,       0],
             [0,        -0.0625,  -0.125,   -0.0625, 0],
             [-0.0625,  -0.125,   -1,       -0.125,  -0.0625],
             [0,        -0.0625,  -0.125,   -0.0625, 0],
             [0,        0,        -0.0625,  0,       0]],

            # 第二通道：绿色抑制/红色增强
            [[0,       0,       0.0625, 0,       0],
             [0,       0.0625,  0.125,  0.0625,  0],
             [0.0625,  0.125,   1,      0.125,   0.0625],
             [0,       0.0625,  0.125,  0.0625,  0],
             [0,       0,       0.0625, 0,       0]]
        ]])

        self.blue_yellow_suppress = self.red_green_suppress.detach().clone().requires_grad_(learning).to(device)
        self.p = p
        self.k = torch.tensor((1 / (1 + 1.5 ** 2.2 + 0.6 ** 2.2)) ** 1 / 2.2, requires_grad=learning).to(device) # 亮度归一化，保不同亮度条件下的颜色感知一致性
        self.r_w = torch.tensor(1., requires_grad=learning).to(device) # L-视锥细胞（长波）基准敏感度
        self.g_w = torch.tensor(1.5, requires_grad=learning).to(device) # M-视锥细胞（中波）最高敏感度
        self.b_w = torch.tensor(0.6, requires_grad=learning).to(device) # S-视锥细胞（短波）较低敏感度
        self.gama = torch.tensor(2.2, requires_grad=learning).to(device) # 模拟人眼的亮度感知非线性