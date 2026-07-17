"""
BLIP 图像描述 Web 界面
使用 Gradio 构建
"""
import os
import torch
import gradio as gr
from PIL import Image

from model import ImageCaptionModel


# 全局模型（只加载一次）
model = None
device = None


def load_model_once():
    """全局加载模型"""
    global model, device
    if model is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")
        print("加载 BLIP 模型...")
        model = ImageCaptionModel()
        model = model.to(device)
        model.eval()
        print("模型加载完成！")
    return model


def generate_caption(image):
    """
    Gradio 回调函数：生成图片描述

    Args:
        image: PIL Image（Gradio 传入）

    Returns:
        caption: 生成的描述
    """
    if image is None:
        return "请先上传图片"

    m = load_model_once()

    # 确保是 PIL Image
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    else:
        image = image.convert('RGB')

    caption = m.generate_caption(image)
    return caption


def create_interface():
    """创建 Gradio 界面"""
    with gr.Blocks(title="BLIP 图像描述生成") as demo:
        gr.Markdown("""
        # 🖼️ BLIP 图像描述生成器

        上传一张图片，AI 会自动生成描述文字。

        基于 Salesforce BLIP 模型。
        """)

        with gr.Row():
            with gr.Column():
                input_image = gr.Image(
                    type="pil",
                    label="上传图片",
                    height=400
                )
                submit_btn = gr.Button("生成描述", variant="primary")

            with gr.Column():
                output_text = gr.Textbox(
                    label="生成的描述",
                    lines=3,
                    placeholder="描述将显示在这里..."
                )

        # 示例图片
        examples = []
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        example_dir = os.path.join(project_root, 'data', 'images')
        if os.path.exists(example_dir):
            for f in sorted(os.listdir(example_dir))[:3]:
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    examples.append(os.path.join(example_dir, f))

        if examples:
            gr.Examples(
                examples=examples,
                inputs=input_image,
                label="示例图片"
            )

        # 绑定事件
        submit_btn.click(
            fn=generate_caption,
            inputs=input_image,
            outputs=output_text
        )

        # 回车也触发
        input_image.change(
            fn=generate_caption,
            inputs=input_image,
            outputs=output_text
        )

    return demo


if __name__ == '__main__':
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )

