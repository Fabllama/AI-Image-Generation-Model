import gradio as gr
from PIL import Image
from scripts.model_dreambooth_lora_img2img import generate_360_panorama

# Placeholder for your model call
def generate_panorama(input_image, prompt):
    # Resize and convert image like your current script
    init_image = input_image.convert("RGB").resize((1024, 512), Image.LANCZOS)
    
    # Base prompt logic
    base_prompt = "360 degree panorama projection of "
    final_prompt = base_prompt + prompt

    # 🔥 Call the actual model function
    output_image = generate_360_panorama(input_image, final_prompt)

    return output_image

# UI Layout
with gr.Blocks() as demo:
    gr.Markdown("## 360° Panorama Generator (LoRA + DreamBooth)")

    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Upload Image")
            input_prompt = gr.Textbox(label="What is the image about?", placeholder="e.g., a snowy mountain")

            generate_btn = gr.Button("Generate 360° Panorama")
        with gr.Column():
            output_img = gr.Image(label="Generated Output")

    generate_btn.click(fn=generate_panorama, inputs=[input_img, input_prompt], outputs=output_img)

demo.launch()
