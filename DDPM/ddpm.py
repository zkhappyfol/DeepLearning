import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from denoising_diffusion_pytorch import Unet
import matplotlib.pyplot as plt
import numpy as np

# --- 1. 配置 (Configuration) ---
# 定义模型和训练的超参数
TIMESTEPS = 200
IMG_SIZE = 32  # MNIST 原始是 28x28，我们放大到 32x32
BATCH_SIZE = 128
EPOCHS = 5 # 为了快速演示，只训练5个epoch
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 2. 噪声调度器 (Noise Scheduler) ---
# 这部分和我们之前讨论的一样，用于生成噪声时间表
def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

betas = linear_beta_schedule(timesteps=TIMESTEPS)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, axis=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)

# --- 3. 前向加噪 (Forward Process) ---
# 同样，这个函数负责在任意时间步 t 对图片进行加噪
def q_sample(x_start, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x_start)
    
    # 提取对应时间步 t 的系数
    sqrt_alpha_t = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1).to(DEVICE)
    sqrt_one_minus_alpha_t = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1).to(DEVICE)
    
    noisy_image = sqrt_alpha_t * x_start + sqrt_one_minus_alpha_t * noise
    return noisy_image

# --- 4. 数据加载 (DataLoader) - 【这是新增的部分】---
# 定义数据预处理步骤
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)), # 统一图片尺寸
    transforms.ToTensor(),                   # 转换成 Tensor
    transforms.Lambda(lambda t: (t * 2) - 1) # 将像素值从 [0, 1] 归一化到 [-1, 1]
])

# 下载并加载 MNIST 数据集
dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


# --- 5. 模型、优化器、损失函数 (Model, Optimizer, Loss) ---
model = Unet(
    dim=64,
    dim_mults=(1, 2, 4), # 相比之前减少了一层，以适应更小的图片
    channels=1           # MNIST 是灰度图，通道为1
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
mse_loss = torch.nn.MSELoss()

# --- 6. 训练循环 (Training Loop) ---
print("开始训练...")
for epoch in range(EPOCHS):
    for step, (images, _) in enumerate(dataloader):
        optimizer.zero_grad()
        
        clear_images = images.to(DEVICE)
        batch_size = clear_images.shape[0]

        # 随机选择时间步 t
        t = torch.randint(0, TIMESTEPS, (batch_size,), device=DEVICE).long()
        
        # 加噪
        noisy_images, noise = q_sample(x_start=clear_images, t=t), torch.randn_like(clear_images)
        noisy_images_with_noise = q_sample(x_start=clear_images, t=t, noise=noise)


        # 模型预测噪声
        predicted_noise = model(noisy_images_with_noise, t)
        
        # 计算损失
        loss = mse_loss(noise, predicted_noise)
        
        # 反向传播
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Step {step:03d} | Loss: {loss.item():.4f}")

print("训练完成！")

# --- 7. 采样 (Sampling) ---
@torch.no_grad()
def sample(model, image_size, batch_size=16, channels=1):
    shape = (batch_size, channels, image_size, image_size)
    img = torch.randn(shape, device=DEVICE)
    
    print("开始从噪声生成图片...")
    for i in reversed(range(0, TIMESTEPS)):
        t = torch.full((batch_size,), i, device=DEVICE, dtype=torch.long)
        predicted_noise = model(img, t)
        
        alpha_t = alphas[t].view(-1, 1, 1, 1).to(DEVICE)
        alpha_cumprod_t = alphas_cumprod[t].view(-1, 1, 1, 1).to(DEVICE)
        beta_t = betas[t].view(-1, 1, 1, 1).to(DEVICE)
        
        term1 = (1.0 / torch.sqrt(alpha_t)) * (img - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_cumprod_t)) * predicted_noise)
        
        noise = torch.randn_like(img) if i > 0 else torch.zeros_like(img)
        
        term2 = torch.sqrt(beta_t) * noise
        img = term1 + term2
        
        if (i % 20 == 0):
             print(f"Sampling timestep {i:03d}")

    # 将像素值从 [-1, 1] 转换回 [0, 1]
    img = (img + 1) * 0.5
    img = torch.clamp(img, 0, 1)
    return img

# 生成图片并保存
generated_images = sample(model, image_size=IMG_SIZE, batch_size=16, channels=1)

def save_images(images, path, nrow=4):
    grid = transforms.ToPILImage()(torch.cat([
        torch.cat([images[i] for i in range(j, j + nrow)], dim=-1)
        for j in range(0, len(images), nrow)
    ], dim=-2))
    grid.save(path)

save_images(generated_images.cpu(), "generated_digits.png")
print("生成的图片已保存到 generated_digits.png")