from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from safetensors.torch import load_file
import torch

# --- Model IDs ---
base_model_id = "swl-models/toooajk-yagurumagiku-v3-dreambooth"
lora_weights_path = "../output/pytorch_lora_weights.safetensors"

# --- Load pipeline with DreamBooth model ---
pipe = StableDiffusionPipeline.from_pretrained(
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

# --- Inference ---
prompt = "a 360 degree panorama of a scenic city of Sydney"
image = pipe(prompt, num_inference_steps=30).images[0]
image.save("generated_panorama_dreambooth_lora.png")
print("✅ Image saved as 'generated_panorama_dreambooth_lora.png'")
