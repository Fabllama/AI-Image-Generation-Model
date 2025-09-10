from diffusers import StableDiffusionPipeline
from PIL import Image
import torch
from safetensors.torch import load_file
import numpy as np

# 1. Load base model (SD 2.1)
base_model_id = "stabilityai/stable-diffusion-2-1-base"
pipe = StableDiffusionPipeline.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
).to("cuda")

# 2. Load your LoRA weights
lora_weights = "../output/pytorch_lora_weights.safetensors"
unet = pipe.unet
state_dict = load_file(lora_weights)

# Apply LoRA weights manually
for key in state_dict:
    if key in unet.state_dict():
        unet.state_dict()[key].copy_(state_dict[key])

# 3. Optional: load stitched image (or use it as input prompt concept)
# For now, just use prompt
prompt = "a 360 degree panorama of a city, high detail, equirectangular projection"

# 4. Generate image
result = pipe(prompt=prompt, num_inference_steps=30).images[0]

# 5. Save the result
result.save("generated_panorama_lora_only.png")
print("✅ Panorama generated and saved as 'generated_panorama_lora_only.png'")
