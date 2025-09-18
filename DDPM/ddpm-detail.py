import torch
import requests
from PIL import Image
from io import BytesIO
from diffusers import DDPMPipeline, DDPMScheduler
from torchvision import transforms
import numpy as np

# --- 1. 配置 (Configuration) ---
# 使用一个在CIFAR-10上预训练好的DDPM模型
model_id = "google/ddpm-cifar10-32" 

# 示例图片的URL，你也可以换成自己的图片链接
# 注意：图片会被缩放到32x32以匹配模型
#image_url = "https://purl.org/dc/dcmitype/StillImage" # A cat image
# 示例图片的URL，【修正】使用一个直接指向.jpg文件的稳定链接
image_url = "https://raw.githubusercontent.com/huggingface/diffusers/main/docs/source/en/images/cat.png"


# 可视化设置
num_forward_steps_to_show = 10  # 在加噪过程中展示10个步骤
num_inference_steps = 50       # 在去噪过程中使用50步
output_forward = "forward_process_visualization.png"
output_reverse_gif = "denoising_process.gif"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# --- 2. 加载预训练模型和调度器 ---
# DDPMPipeline 封装了U-Net模型和调度器，非常方便
pipeline = DDPMPipeline.from_pretrained(model_id).to(DEVICE)
scheduler = pipeline.scheduler
model = pipeline.unet

# --- 3. 加载并预处理单张图片 ---
def download_image(url):
    response = requests.get(url)
    return Image.open(BytesIO(response.content)).convert("RGB")

def preprocess_image(image):
    # 模型需要 32x32 的图片，并且像素值在 [-1, 1] 之间
    preprocess = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    return preprocess(image).unsqueeze(0) # 添加 batch 维度

#print("Downloading and preprocessing image...")
#input_image_pil = download_image(image_url)


# --- 3. 加载并预处理单张图片 ---
print("Loading local image...")
# 【修改这里】直接打开你放在文件夹里的图片文件
image_path = "my_cat.jpg"  # <--- 把这里换成你的图片文件名
input_image_pil = Image.open(image_path).convert("RGB")
# ... 后面的 preprocess_image 函数调用保持不变
input_image_tensor = preprocess_image(input_image_pil).to(DEVICE)

# --- 4. 可视化正向过程 (加噪) ---
print("Generating forward process visualization...")
forward_images = []
# 我们选择一些有代表性的时间步来展示
forward_timesteps = torch.linspace(0, scheduler.config.num_train_timesteps - 1, steps=num_forward_steps_to_show).long()

# 为每个选择的时间步添加噪声
for t in forward_timesteps:
    noise = torch.randn_like(input_image_tensor)
    noisy_image = scheduler.add_noise(input_image_tensor, noise, t.unsqueeze(0))
    forward_images.append(noisy_image)

# 将图片张量转换回PIL Image以便保存
def tensor_to_pil(tensor):
    # Denormalize
    tensor = (tensor.clamp(-1, 1) + 1) / 2
    tensor = (tensor * 255).type(torch.uint8)
    return transforms.ToPILImage()(tensor.squeeze(0).cpu())

# 创建一个网格图来展示加噪过程
def create_grid(images, rows, cols):
    grid = Image.new('RGB', (32 * cols, 32 * rows))
    for i, img in enumerate(images):
        grid.paste(img, ((i % cols) * 32, (i // cols) * 32))
    return grid

pil_forward_images = [tensor_to_pil(img) for img in forward_images]
forward_grid = create_grid(pil_forward_images, 1, num_forward_steps_to_show)
forward_grid.save(output_forward)
print(f"Forward process visualization saved to {output_forward}")


# --- 5. 可视化逆向过程 (去噪) ---
print("Generating reverse process visualization (GIF)...")
# 首先，我们将原始图片完全加噪，得到我们去噪的起点
noise = torch.randn_like(input_image_tensor)
start_image_noisy = scheduler.add_noise(input_image_tensor, noise, torch.tensor([scheduler.config.num_train_timesteps - 1]))

# 设置推理步数
scheduler.set_timesteps(num_inference_steps)
denoising_process_images = []

image = start_image_noisy
# 逆向循环，一步步去噪
for t in scheduler.timesteps:
    with torch.no_grad():
        # 1. 模型预测噪声
        noise_pred = model(image, t).sample
    
    # 2. 使用调度器计算上一步的图片状态
    image = scheduler.step(noise_pred, t, image).prev_sample
    
    # 每隔几步保存一张图片用于制作GIF
    if int(t) % 5 == 0 or t == scheduler.timesteps[-1]:
       denoising_process_images.append(tensor_to_pil(image))

# 保存为GIF
denoising_process_images[0].save(
    output_reverse_gif, 
    save_all=True, 
    append_images=denoising_process_images[1:], 
    duration=150, 
    loop=0
)
print(f"Reverse process GIF saved to {output_reverse_gif}")