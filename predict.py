import json
import sys
import os
import csv
import argparse
from pathlib import Path
from PIL import Image
import torch
import torchvision.transforms as transforms
import model
import time

index_to_id = json.load(open(r"F:\文件\竞赛、项目经历\CNN_flower\model\config.json", 'r', encoding='utf-8'))

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='图像分类预测')
    parser.add_argument('image_folder', type=str, help='包含图像的文件夹路径')
    parser.add_argument('output_csv', type=str, help='输出CSV文件路径')
    return parser.parse_args()

def load_model():
    Model = model.Model
    Model.load_state_dict(torch.load(r"F:\文件\竞赛、项目经历\CNN_flower\model\best_model.pth"))
    Model.eval()
    return Model

def predict_image(Model, image_path, transform):
    """对单张图像进行预测"""
    try:
        image = Image.open(image_path).convert('RGB') # 加载图片为RGB三通道
        image_tensor = transform(image).unsqueeze(0).to(model.device)

        with torch.no_grad(): # 推理时关闭梯度计算
            outputs = torch.nn.functional.softmax(Model(image_tensor), dim=1)
            confidence, predicted = torch.max(outputs, 1)

        return predicted.item(), confidence.item()
    except Exception as e:
        print(f"处理图像 {image_path} 时出错: {e}")
        return None, None

def main():
    # 解析命令行参数
    args = parse_arguments()

    # 检查文件夹是否存在
    if not os.path.isdir(args.image_folder):
        print(f"错误: 文件夹 {args.image_folder} 不存在")
        sys.exit(1)

    # 创建输出目录（如果需要）
    output_dir = os.path.dirname(args.output_csv)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 加载模型
    print("正在加载模型...")
    model = load_model()

    # 图像预处理
    transform = transforms.Compose([
        transforms.Resize((600,600)),
        transforms.ToTensor()
    ])

    # 支持的图像格式
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

    # 获取所有图像文件
    image_files = []
    for file_path in Path(args.image_folder).rglob('*'):
        if file_path.suffix.lower() in valid_extensions:
            image_files.append(file_path)

    print(f"找到 {len(image_files)} 张图像")

    # 创建CSV文件并写入结果
    with open(args.output_csv, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        # 写入表头
        writer.writerow(['filename', 'category_id', 'confidence'])
        total_time = 0

        processed = 0
        for image_path in image_files:
            start_time = time.time()
            # 进行预测
            class_id, confidence = predict_image(model, image_path, transform)
            end_time = time.time()
            processing_time = (end_time - start_time) * 1000  # 转换为毫秒
            total_time += processing_time
            if class_id is not None and confidence is not None:
                # 获取图片文件名
                image_name = image_path.name
                # 写入结果
                writer.writerow([image_name, index_to_id[class_id], f"{confidence:.4f}"])

            processed += 1
            if processed % 100 == 0:
                avg_time = total_time / processed
                print(f"已处理 {processed}/{len(image_files)} 张图像，平均每张图片用时: {avg_time:.2f} 毫秒")

    print(f"预测完成！结果已保存到: {args.output_csv}")


if __name__ == "__main__":
    main()