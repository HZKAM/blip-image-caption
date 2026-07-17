"""
BLIP 图像描述推理脚本
支持单张图片和批量处理
"""
import os
import sys
import argparse
from PIL import Image
from tqdm import tqdm

from model import ImageCaptionModel, get_project_root


def predict_single(image_path, model, device):
    """
    对单张图片生成描述

    Args:
        image_path: 图片路径
        model: ImageCaptionModel 实例
        device: 计算设备

    Returns:
        caption: 生成的描述
    """
    image = Image.open(image_path).convert('RGB')
    caption = model.generate_caption(image)
    return caption


def predict_batch(image_dir, model, device, output_file=None):
    """
    批量处理文件夹中的图片

    Args:
        image_dir: 图片文件夹路径
        model: ImageCaptionModel 实例
        device: 计算设备
        output_file: 可选，结果保存路径

    Returns:
        results: [(图片名, 描述), ...]
    """
    # 支持的图片格式
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

    image_files = [f for f in os.listdir(image_dir) 
                   if f.lower().endswith(valid_exts)]
    image_files.sort()

    if not image_files:
        print(f"未找到图片文件: {image_dir}")
        return []

    print(f"找到 {len(image_files)} 张图片，开始生成描述...")

    results = []
    for filename in tqdm(image_files, desc="生成描述"):
        image_path = os.path.join(image_dir, filename)
        try:
            caption = predict_single(image_path, model, device)
            results.append((filename, caption))
            print(f"  {filename}: {caption}")
        except Exception as e:
            print(f"  {filename}: 处理失败 - {e}")

    # 保存结果
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            for filename, caption in results:
                f.write(f"{filename}\t{caption}\n")
        print(f"\n结果已保存到: {output_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description='BLIP 图像描述生成')
    parser.add_argument('--image', '-i', type=str, help='单张图片路径')
    parser.add_argument('--dir', '-d', type=str, help='图片文件夹路径（批量处理）')
    parser.add_argument('--output', '-o', type=str, help='批量处理结果保存路径')
    args = parser.parse_args()

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载模型
    print("加载 BLIP 模型...")
    model = ImageCaptionModel()
    model = model.to(device)
    model.eval()
    print("模型加载完成！\n")

    if args.image:
        # 单张图片处理
        if not os.path.exists(args.image):
            print(f"错误: 图片不存在 {args.image}")
            return

        print(f"图片: {args.image}")
        print("-" * 50)
        caption = predict_single(args.image, model, device)
        print(f"描述: {caption}")

    elif args.dir:
        # 批量处理
        if not os.path.isdir(args.dir):
            print(f"错误: 目录不存在 {args.dir}")
            return

        predict_batch(args.dir, model, device, args.output)

    else:
        # 默认：处理测试图片
        project_root = get_project_root()
        test_image = os.path.join(project_root, 'data', 'images', '001.jpg')

        if os.path.exists(test_image):
            print(f"图片: {test_image}")
            print("-" * 50)
            caption = predict_single(test_image, model, device)
            print(f"描述: {caption}")
        else:
            print("未找到测试图片，请使用 --image 或 --dir 参数指定图片")
            print("示例:")
            print("  python inference.py --image data/images/001.jpg")
            print("  python inference.py --dir data/images --output captions.txt")


if __name__ == '__main__':
    import torch
    main()

