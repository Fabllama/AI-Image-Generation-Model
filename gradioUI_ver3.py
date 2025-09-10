import gradio as gr
from PIL import Image
from scripts.model_dreambooth_lora_img2img import generate_360_panorama
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

# Load the captioning model (BLIP) once
caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to("cuda")

# Function to auto-generate caption from image
def auto_generate_caption(image: Image.Image) -> str:
    inputs = caption_processor(images=image, return_tensors="pt").to("cuda")
    out = caption_model.generate(**inputs)
    caption = caption_processor.decode(out[0], skip_special_tokens=True)
    return caption

# Main function called by Gradio
def generate_panorama(input_image):
    if input_image is None:
        return None

    # Auto-caption the image
    caption = auto_generate_caption(input_image)

    # Build final prompt
    final_prompt = "360 degree panorama projection of " + caption
    print(f"🧠 Auto-caption: {caption}")
    print(f"🖼️ Final prompt: {final_prompt}")

    # Generate image
    return generate_360_panorama(input_image, final_prompt)

# Gradio UI layout
with gr.Blocks(css="""
body {
    background-color: #111111;
    font-family: 'Segoe UI', sans-serif;
    color: white;
}
.gradio-container {
    background-color: #1e1e1e;
    border-radius: 20px;
    padding: 20px;
    max-width: 1500px;
    margin: auto;
    box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
}
.gr-button {
    background-color: #4F46E5;
    color: white;
    border-radius: 8px;
    font-weight: bold;
    padding: 10px 20px;
}
.gr-button:hover {
    background-color: #4338CA;
}
""") as demo:
    gr.Markdown("## 360° Panorama Generator (SD + LoRA + DreamBooth)")

    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Upload Image", sources=["upload"])
            generate_btn = gr.Button("Generate 360° Panorama")
        with gr.Column():
            output_img = gr.Image(label="Generated Output")

    generate_btn.click(fn=generate_panorama, inputs=[input_img], outputs=output_img)

demo.launch()
