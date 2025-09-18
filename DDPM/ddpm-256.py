import torch
from PIL import Image
from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel
from torchvision import transforms
import numpy as np
import os
import matplotlib.pyplot as plt 
from torchvision.utils import make_grid

# --- 1. 配置 (Configuration) ---
# 使用一个在 CelebAHQ 数据集上预训练好的DDPM模型 (支持 256x256)
model_id = "google/ddpm-ema-celebahq-256" 

# 可视化设置
IMAGE_SIZE = 256 
num_forward_steps_to_show = 10  # 在加噪过程中展示10个步骤
num_inference_steps = 50       # 在去噪过程中使用50步
output_forward = "forward_process_visualization_256.png"
output_reverse_gif = "denoising_process_256.gif"

# 【修改这里】你本地的图片文件名
local_image_path = "my_cat.jpg" 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# --- 2. 加载预训练模型和调度器 ---
print(f"Loading model: {model_id}...")
pipeline = DDPMPipeline.from_pretrained(model_id, torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE)
scheduler = pipeline.scheduler
model = pipeline.unet

# --- 3. 加载并预处理本地图片 ---
def preprocess_local_image(image_path, size=IMAGE_SIZE):
    """
    加载本地图片并进行预处理。
    """
    print(f"Loading and preprocessing local image: {image_path}...")
    try:
        pil_image = Image.open(image_path).convert("RGB")
    except FileNotFoundError:
        print(f"Error: Local image '{image_path}' not found. Please ensure it's in the same directory as the script.")
        exit()
    except Exception as e:
        print(f"Error loading image '{image_path}': {e}")
        exit()

    preprocess = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]), # 归一化到 [-1, 1]
    ])
    return preprocess(pil_image).unsqueeze(0) # 添加 batch 维度

input_image_tensor = preprocess_local_image(local_image_path, size=IMAGE_SIZE).to(DEVICE)


# --- 4. 可视化正向过程 (加噪) ---
print("Generating forward process visualization...")
forward_images = []
forward_timesteps = torch.linspace(0, scheduler.config.num_train_timesteps - 1, steps=num_forward_steps_to_show).long()

for t in forward_timesteps:
    noise = torch.randn_like(input_image_tensor)
    noisy_image = scheduler.add_noise(input_image_tensor, noise, t.unsqueeze(0))
    forward_images.append(noisy_image)

def tensor_to_pil(tensor):
    tensor = (tensor.clamp(-1, 1) + 1) / 2
    tensor = (tensor * 255).type(torch.uint8)
    return transforms.ToPILImage()(tensor.squeeze(0).cpu())

def create_grid(images_tensor_list, rows, cols, image_size):
    images_normalized = [(img.clamp(-1, 1) + 1) / 2 for img in images_tensor_list]
    grid_tensor = make_grid(torch.cat(images_normalized), nrow=cols)
    return transforms.ToPILImage()(grid_tensor.cpu())

pil_forward_images_grid = create_grid(forward_images, 1, num_forward_steps_to_show, IMAGE_SIZE)
pil_forward_images_grid.save(output_forward)
print(f"Forward process visualization saved to {output_forward}")


# --- 5. 可视化逆向过程 (去噪) ---
print("Generating reverse process visualization (GIF)...")
noise = torch.randn_like(input_image_tensor)
start_image_noisy = scheduler.add_noise(input_image_tensor, noise, torch.tensor([scheduler.config.num_train_timesteps - 1], device=DEVICE))

scheduler.set_timesteps(num_inference_steps)
denoising_process_images = []

image = start_image_noisy
for t in scheduler.timesteps:
    with torch.no_grad():
        #noise_pred = model(image, t).sample
        # 【修正这里】将输入的image张量转换为和模型一致的float16类型
        noise_pred = model(image.to(torch.float16), t).sample
    
    image = scheduler.step(noise_pred, t, image).prev_sample
    
    if int(t) % (num_inference_steps // 10) == 0 or t == scheduler.timesteps[-1] or t == scheduler.timesteps[0]:
       denoising_process_images.append(tensor_to_pil(image))

denoising_process_images[0].save(
    output_reverse_gif, 
    save_all=True, 
    append_images=denoising_process_images[1:], 
    duration=100, 
    loop=0
)
print(f"Reverse process GIF saved to {output_reverse_gif}")