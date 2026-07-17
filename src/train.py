"""
BLIP 图像描述模型微调脚本
使用自己的数据集微调预训练 BLIP 模型
"""
import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from model import ImageCaptionModel, get_project_root


class CaptionDataset(Dataset):
    """图文配对数据集"""

    def __init__(self, jsonl_file):
        self.project_root = get_project_root()
        self.data = []

        if not os.path.isabs(jsonl_file):
            jsonl_file = os.path.join(self.project_root, jsonl_file)

        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    if not os.path.isabs(item['image']):
                        item['image'] = os.path.join(self.project_root, item['image'])
                    self.data.append(item)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image = Image.open(item['image']).convert('RGB')
        caption = item['caption']
        return {'image': image, 'caption': caption}


def collate_fn(batch):
    """自定义 collate"""
    images = [item['image'] for item in batch]
    captions = [item['caption'] for item in batch]
    return {'image': images, 'caption': captions}


def train_epoch(model, dataloader, optimizer, device, epoch):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        images = batch['image']
        captions = batch['caption']

        # 前向传播 + 计算损失
        loss = model(images, captions)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / num_batches
    return avg_loss


def main():
    # 配置
    project_root = get_project_root()
    data_file = 'data/captions.jsonl'
    output_dir = os.path.join(project_root, 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    # 超参数
    batch_size = 4
    num_epochs = 5
    learning_rate = 5e-5

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载数据集
    print(f"加载数据集: {data_file}")
    dataset = CaptionDataset(data_file)
    print(f"数据集大小: {len(dataset)}")

    if len(dataset) == 0:
        print("错误: 数据集为空")
        return

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    # 加载模型
    print("加载 BLIP 模型...")
    model = ImageCaptionModel()
    model = model.to(device)

    # 优化器（只训练部分参数，节省显存）
    optimizer = torch.optim.AdamW(model.model.decoder.parameters(), lr=learning_rate)

    # 训练循环
    print(f"\n开始训练 {num_epochs} 个 epoch...")
    for epoch in range(1, num_epochs + 1):
        avg_loss = train_epoch(model, dataloader, optimizer, device, epoch)
        print(f"Epoch {epoch}/{num_epochs} - 平均损失: {avg_loss:.4f}")

    # 保存模型
    model_path = os.path.join(output_dir, 'blip_model.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, model_path)
    print(f"\n模型已保存到: {model_path}")
    print("训练完成！")


if __name__ == '__main__':
    main()

