import torch
from diffusers import DiffusionPipeline
import time

# --- 1. 配置 (Configuration) ---
# SDXL的模型ID
base_model_id = "stabilityai/stable-diffusion-xl-base-1.0"
refiner_model_id = "stabilityai/stable-diffusion-xl-refiner-1.0"

# 你的文本提示 (Prompt) - 尝试用英文写一些富有想象力的句子！
prompt = "A child with wide, innocent eyes gazes up at a giant, ancient tree whose branches touch the starry, nebulous night sky. The tree's leaves glow softly, forming a canopy of gentle light. Swirling magical dust floats in the air, creating a path towards a whimsical, hidden cottage nestled among the roots. The child's face is filled with pure wonder. Whimsical illustration, magical realism, glowing effects, soft focus, dreamlike, intricate celestial patterns."
# 输出图片的文件名
output_image_path = "sdxl_lion_king.png"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
if DEVICE == "cpu":
    print("Warning: Running on CPU will be extremely slow.")

# --- 2. 加载 SDXL 基础模型 (Base Model) ---
print("Loading SDXL Base model...")
# 使用 float16 精度以节省显存，variant="fp16" 会下载优化过的半精度版本
base = DiffusionPipeline.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True
)
#base.to(DEVICE)
# 如果你的显存非常紧张 (例如8GB), 开启这个选项可以将不用的模型组件移动到CPU
base.enable_model_cpu_offload()

# --- 3. 加载 SDXL 精炼模型 (Refiner Model) ---
print("Loading SDXL Refiner model...")
refiner = DiffusionPipeline.from_pretrained(
    refiner_model_id,
    text_encoder_2=base.text_encoder_2,
    vae=base.vae, # 复用基础模型的VAE和Text Encoder以节省显存
    torch_dtype=torch.float16,
    use_safetensors=True,
    variant="fp16",
)
#refiner.to(DEVICE)
refiner.enable_model_cpu_offload()

# --- 4. 两阶段生成过程 ---
# 定义基础模型和精炼模型的分工界限 (例如，基础模型负责前80%的去噪)
n_steps = 40
high_noise_frac = 0.8

print(f"Generating image with prompt: '{prompt}'")
start_time = time.time()

# --- 第一阶段: 基础模型在潜在空间中生成 ---
# 我们让基础模型生成到高噪声阶段，并且输出为潜在向量 (latents)
latents = base(
    prompt=prompt,
    num_inference_steps=n_steps,
    denoising_end=high_noise_frac,
    output_type="latent",
).images

# --- 第二阶段: 精炼模型在潜在向量上继续去噪 ---
# 精炼模型接收基础模型生成的潜在向量，并从同样的高噪声阶段开始工作
image = refiner(
    prompt=prompt,
    num_inference_steps=n_steps,
    denoising_start=high_noise_frac,
    image=latents,
).images[0]

end_time = time.time()
print(f"Image generated in {end_time - start_time:.2f} seconds.")

# --- 5. 保存结果 ---
image.save(output_image_path)
print(f"Image saved to {output_image_path}")