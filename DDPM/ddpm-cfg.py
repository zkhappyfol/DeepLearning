import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from diffusers import UNet2DModel, DDPMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup
from accelerate import Accelerator
import torch.nn.functional as F
from PIL import Image
import os

# --- 1. 配置 (Configuration) ---
config = {
    "dataset": "cifar10",
    "image_size": 32,
    "channels": 3,
    "num_classes": 10, # CIFAR-10有10个类别
    "batch_size": 128,
    "num_epochs": 50, # 训练50个epoch以获得不错的效果
    "learning_rate": 1e-4,
    "num_train_timesteps": 1000,
    "num_inference_steps": 50, # 推理时使用更少的步数
    "guidance_scale": 7.5, # CFG指导强度
    "output_dir": "cifar10_ddpm"
}

os.makedirs(config["output_dir"], exist_ok=True)

# --- 2. 数据加载 (DataLoader) ---
preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]), # 归一化到 [-1, 1]
])
dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=preprocess)
dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

# --- 3. 模型与调度器 (Model & Scheduler) ---
# U-Net模型现在需要知道类别的数量，以便接收条件输入
model = UNet2DModel(
    sample_size=config["image_size"],
    in_channels=config["channels"],
    out_channels=config["channels"],
    layers_per_block=2,
    block_out_channels=(128, 128, 256, 256, 512, 512),
    down_block_types=(
        "DownBlock2D", "DownBlock2D", "DownBlock2D",
        "DownBlock2D", "AttnDownBlock2D", "DownBlock2D",
    ),
    up_block_types=(
        "UpBlock2D", "AttnUpBlock2D", "UpBlock2D",
        "UpBlock2D", "UpBlock2D", "UpBlock2D",
    ),
    num_class_embeds=config["num_classes"], # <-- 关键：告诉模型有10个类别
)

noise_scheduler = DDPMScheduler(num_train_timesteps=config["num_train_timesteps"])
optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
lr_scheduler = get_cosine_schedule_with_warmup(
    optimizer=optimizer,
    num_warmup_steps=500,
    num_training_steps=(len(dataloader) * config["num_epochs"]),
)

# --- 4. 训练 (Training with Accelerate) ---
accelerator = Accelerator()
model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
    model, optimizer, dataloader, lr_scheduler
)

print("开始训练...")
for epoch in range(config["num_epochs"]):
    model.train()
    total_loss = 0.0
    for step, (images, labels) in enumerate(dataloader):
        # 1. 随机加噪
        noise = torch.randn_like(images)
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (images.shape[0],), device=images.device).long()
        noisy_images = noise_scheduler.add_noise(images, noise, timesteps)
        
        with accelerator.accumulate(model):
            # 2. 模型预测噪声，注意这里传入了labels作为条件
            noise_pred = model(noisy_images, timesteps, class_labels=labels).sample

            # 3. 计算损失
            loss = F.mse_loss(noise_pred, noise)
            accelerator.backward(loss)
            
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{config['num_epochs']} | Loss: {avg_loss:.4f}")

    # --- 5. 每隔几个epoch就生成并保存一次图片 ---
    if (epoch + 1) % 5 == 0:
        model.eval()
        print(f"Epoch {epoch+1}: 生成图片...")
        
        # 我们为每个类别生成一张图片
        labels_to_generate = torch.arange(config["num_classes"]).long().to(accelerator.device)
        
        # 从纯噪声开始
        images = torch.randn((config["num_classes"], config["channels"], config["image_size"], config["image_size"])).to(accelerator.device)
        
        # 设置推理的步数
        noise_scheduler.set_timesteps(config["num_inference_steps"])

        for t in noise_scheduler.timesteps:
            # --- 这是CFG的核心 ---
            # 1. 扩展输入以同时进行条件和非条件预测
            latent_model_input = torch.cat([images] * 2) # (2 * num_classes, C, H, W)
            
            # 2. 预测噪声
            with torch.no_grad():
                noise_pred = model(latent_model_input, t, class_labels=torch.cat([labels_to_generate, torch.zeros_like(labels_to_generate)])).sample
            
            # 3. 分离条件和非条件的预测
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
            
            # 4. 应用CFG公式
            noise_pred = noise_pred_uncond + config["guidance_scale"] * (noise_pred_cond - noise_pred_uncond)
            # --- CFG结束 ---
            
            # 5. 使用调度器计算上一步的图片状态
            images = noise_scheduler.step(noise_pred, t, images).prev_sample

        # 保存图片
        images_cpu = (images.clamp(-1, 1) + 1) / 2 # denormalize
        images_cpu = (images_cpu * 255).type(torch.uint8).cpu().permute(0, 2, 3, 1).numpy()
        pil_images = [Image.fromarray(img) for img in images_cpu]
        
        # 将图片拼接成一个网格
        grid = Image.new('RGB', (config["image_size"] * config["num_classes"], config["image_size"]))
        for i, img in enumerate(pil_images):
            grid.paste(img, (i * config["image_size"], 0))
        
        grid.save(os.path.join(config["output_dir"], f"sample_epoch_{epoch+1}.png"))

print("训练和生成完成！")