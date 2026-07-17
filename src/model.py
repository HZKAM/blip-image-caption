"""
BLIP 图像描述生成模型封装
"""
import os
import torch
import torch.nn as nn
from transformers import BlipProcessor, BlipForConditionalGeneration


def get_project_root():
    """获取项目根目录"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ImageCaptionModel(nn.Module):
    """基于 BLIP 的图像描述生成模型"""

    def __init__(self, model_name="Salesforce/blip-image-captioning-base"):
        """
        Args:
            model_name: HuggingFace 上的 BLIP 模型名称
        """
        super().__init__()

        # 检查是否有本地模型
        project_root = get_project_root()
        local_path = os.path.join(project_root, "models", "blip-image-captioning-base")

        if os.path.exists(local_path) and os.path.exists(os.path.join(local_path, "config.json")):
            print(f"使用本地模型: {local_path}")
            model_path = local_path
        else:
            print(f"使用在线模型: {model_name}")
            model_path = model_name

        self.processor = BlipProcessor.from_pretrained(model_path)
        self.model = BlipForConditionalGeneration.from_pretrained(model_path)

    def generate_caption(self, image, max_length=50, num_beams=4):
        """
        生成图片描述

        Args:
            image: PIL Image 对象
            max_length: 生成文本的最大长度
            num_beams: beam search 的 beam 数量

        Returns:
            caption: 生成的描述字符串
        """
        inputs = self.processor(images=image, return_tensors="pt")

        # 将输入移动到模型所在设备
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # 生成描述
        output = self.model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True
        )

        caption = self.processor.decode(output[0], skip_special_tokens=True)
        return caption

    def generate_captions(self, images, max_length=50, num_beams=4):
        """
        批量生成图片描述

        Args:
            images: PIL Image 对象列表
            max_length: 生成文本的最大长度
            num_beams: beam search 的 beam 数量

        Returns:
            captions: 描述字符串列表
        """
        inputs = self.processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        outputs = self.model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True
        )

        captions = [self.processor.decode(output, skip_special_tokens=True) for output in outputs]
        return captions

    def forward(self, images, captions=None):
        """
        前向传播（用于训练）

        Args:
            images: PIL Image 列表
            captions: 目标描述文本列表（训练时使用）

        Returns:
            loss: 如果提供了 captions，返回损失值
            logits: 如果没有提供 captions，返回生成的 token logits
        """
        if captions is not None:
            # 训练模式：计算损失
            inputs = self.processor(
                images=images,
                text=captions,
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            outputs = self.model(**inputs, labels=inputs["input_ids"])
            return outputs.loss
        else:
            # 推理模式
            return self.generate_captions(images)

