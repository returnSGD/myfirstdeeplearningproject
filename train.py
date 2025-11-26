import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn, optim
from model import Model
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image
device = torch.device("cuda")

class 数据集(Dataset):
    def __init__(self,df,data_path,transform=None):
        super().__init__()
        self.df = df
        self.img_dir = data_path # 图片文件夹路径
        self.transform = transform

    def __len__(self):
        # 返回数据集中的样本总数
        return len(self.df)

    def __getitem__(self, idx):
        # 通过索引idx获取一个样本
        img_name = self.df.iloc[idx, 0]  # 假设CSV第一列是图片文件名
        label = self.df['class'].iloc[idx]  # 从DataFrame的'class'列取标签（编码后的整数）

        # 构建图片的完整路径并加载图片
        img_path = os.path.join(self.img_dir, img_name)# 拼接：图片文件夹路径 + 文件名
        try:
            image = Image.open(img_path).convert('RGB')  # 确保图像为RGB三通道格式
        except:
            print(img_path,"有误")
            exit()
        # 应用图像变换（例如预处理和数据增强）
        if self.transform:
            image = self.transform(image)

        return image, label

csv_file = r'train_labels.csv'
img_dir = r'F:\文件\竞赛、项目经历\CNN_flower\train'

transform = transforms.Compose([ # 加强鲁棒性
    transforms.Resize((600, 600)), # 强制将图片缩放到600x600（统一模型输入尺寸）
    transforms.RandomHorizontalFlip(p=0.5),   # 随机旋转
    transforms.ColorJitter(
        brightness=0.3,  # 亮度随机变化 ±30%
        contrast=0.3,  # 对比度随机变化 ±30%
        saturation=0.2,  # 饱和度随机变化 ±20%
        hue=0.1  # 色调随机变化 ±10%
    ),
    transforms.ToTensor(), # 转为PyTorch张量：(H,W,C)→(C,H,W)，且像素值从[0,255]归一化到[0,1]
])

df=pd.read_csv(csv_file)
标签编码器=LabelEncoder()
df['class']=标签编码器.fit_transform(df['category_id'])

训练集 = 数据集(
    df,
    img_dir,
    transform=transform
)

def train_model(model, train_loader, criterion, optimizer, num_epochs=3):
    model.train() # 训练模式
    train_losses = [] # 记录每个epoch的平均损失

    for epoch in range(num_epochs):
        running_loss = 0.0 # 累计当前epoch的总损失
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad() # 梯度清零（避免上一轮梯度累积）
            outputs = model(inputs) # 前向传播：模型输出预测结果
            #print(outputs,labels,outputs.shape)
            loss = criterion(outputs, labels) # 计算损失
            loss.backward() # 反向传播
            optimizer.step() # 参数更新

            running_loss += loss.item()

            if i % 100 == 99:  # 每100个batch打印一次
                print(f'Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss.item():.4f}')
        torch.save(model.state_dict(), 'F:/文件/竞赛、项目经历/CNN_flower/model/best_model.pth')
        print('模型已保存')
        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)
        print(f'Epoch [{epoch + 1}/{num_epochs}], Average Loss: {epoch_loss:.4f}')

    return train_losses

print("模型参数量:", sum(p.numel() for p in Model.parameters()))

if __name__ == '__main__':
    训练加载器 = DataLoader(
        dataset=训练集,
        batch_size=8,
        num_workers=4,
        shuffle=True
    )

    criterion = nn.CrossEntropyLoss()
    try:
        Model.load_state_dict(torch.load("../model/best_model.pth"))
    except FileNotFoundError:
        print('未检测到已保存模型')
    Model = Model.to(device)
    optimizer = optim.Adam(Model.parameters(), lr=0.001)

    train_model(Model,训练加载器,criterion,optimizer)