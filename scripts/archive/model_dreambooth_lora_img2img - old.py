from diffusers import StableDiffusionImg2ImgPipeline, UNet2DConditionModel
from safetensors.torch import load_file
from PIL import Image
import torch

# --- Model IDs ---
base_model_id = "swl-models/toooajk-yagurumagiku-v3-dreambooth"
lora_weights_path = "../output/pytorch_lora_weights.safetensors"
input_image_path = "../data/img0022.jpg"

# --- Load pipeline with DreamBooth model ---
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    safety_checker=None,
).to("cuda")

# --- Apply LoRA weights manually ---
unet: UNet2DConditionModel = pipe.unet
lora_state_dict = load_file(lora_weights_path)

for key in lora_state_dict:
    if key in unet.state_dict():
        unet.state_dict()[key].copy_(lora_state_dict[key])

# --- Load input image ---
init_image = Image.open(input_image_path).convert("RGB").resize((1024, 512), Image.LANCZOS)

# --- Inference ---
prompt = "a 360 degree panorama projection of empty room"
image = pipe(prompt=prompt, image=init_image, strength=0.6, guidance_scale=8).images[0]

# --- Save result ---
image.save("output/generated_panorama_dreambooth_lora_img2img.png")
print("✅ Image saved as 'generated_panorama_dreambooth_lora_img2img.png'")
