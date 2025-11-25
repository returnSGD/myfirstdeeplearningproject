import torch
import torchvision.models as models

device = torch.device("cuda")

class 仿生预处理(torch.nn.Module):
    def __init__(self,设备,可学习=False,**p):
        super().__init__() # 继承torch.nn.Module的初始化方法
        self.红绿拮抗核=torch.tensor([[
            # 第一个通道（对应R通道）：中心抑制、周围抑制（负权重）
                               [ [0,0,-0.0625,0,0],
                            [0,-0.0625,-0.125,-0.0625,0],
                          [-0.0625,-0.125,-1,-0.125,-0.0625],
                            [0,-0.0625,-0.125,-0.0625,0],
                                 [0,0,-0.0625,0,0]],
            # 第二个通道（对应G通道）：中心兴奋、周围兴奋（正权重）
                               [ [0, 0, 0.0625, 0, 0],
                            [0, 0.0625, 0.125, 0.0625, 0],
                          [0.0625, 0.125, 1, 0.125, 0.0625],
                            [0, 0.0625, 0.125, 0.0625, 0],
                                 [0, 0, 0.0625, 0, 0]],
                                ]],requires_grad=可学习).to(设备)
        self.蓝黄拮抗核 = self.红绿拮抗核.detach().clone().requires_grad_(可学习).to(设备)
        self.p=p
        # 归一化系数：确保亮度通道的尺度一致性
        self.k=torch.tensor((1/(1+1.5**2.2+0.6**2.2))**1/2.2,requires_grad=可学习).to(设备)
        self.r_w=torch.tensor(1.,requires_grad=可学习).to(设备)
        self.g_w=torch.tensor(1.5,requires_grad=可学习).to(设备)
        self.b_w=torch.tensor(0.6,requires_grad=可学习).to(设备)
        self.gama=torch.tensor(2.2,requires_grad=可学习).to(设备) # 模拟人眼对暗部的感知

    def forward(self,rgb):
        # 1. 提取R/G通道，用于红绿拮抗
        rg=rgb[:,:2,:,:]
        R,G,B=rgb[:,0,:,:],rgb[:,1,:,:],rgb[:,2,:,:]
        # 2. 计算黄通道Y（简化：黄=红+绿的平均）
        Y=(R+G)/2
        # 3. 计算亮度通道l（模拟人眼亮度感知）
        l=self.k*((self.r_w*R/1)**self.gama+(self.g_w*(G/1))**self.gama+(self.b_w*(B/1))**self.gama)**(1/self.gama)
        l=l.unsqueeze(1)
        r_g=torch.conv2d(input=rg,weight=self.红绿拮抗核,**self.p) # 4. 红绿拮抗响应：2通道输入→1通道输出
        y_b=torch.conv2d(input=torch.stack([Y,B],dim=1),weight=self.蓝黄拮抗核,**self.p) # 5. 蓝黄拮抗响应：Y（黄）和B（蓝）堆叠为2通道→1通道输出
        return torch.cat([l,r_g,y_b],dim=1) # 6. 拼接3个特征通道：亮度l + 红绿拮抗r_g + 蓝黄拮抗y_b→[N,3,H,W]

# 第一层：仿生预处理（固定参数，不训练）→第二层：ResNet18（无预训练权重，从头训练）→第三层：ReLU激活（增加非线性）→第四层：全连接层（1000维→100维，适配100分类任务）
Model=torch.nn.Sequential(仿生预处理(device,可学习=False,stride=(1, 1), padding=(2, 2), bias=None),models.resnet18(weights=None),torch.nn.ReLU(),torch.nn.Linear(1000,100))
Model = Model.to(device)
