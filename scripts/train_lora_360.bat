@echo off
echo Activating Conda environment...

call D:\anaconda3\Scripts\activate.bat ai360

echo Starting LoRA training for 360 panorama...

accelerate launch train_text_to_image_lora.py ^
  --pretrained_model_name_or_path="stabilityai/stable-diffusion-2-1-base" ^
  --train_data_dir="../data" ^
  --image_column="image" ^
  --caption_column="text" ^
  --output_dir="../output" ^
  --resolution=512 ^
  --train_batch_size=1 ^
  --gradient_accumulation_steps=4 ^
  --learning_rate=1e-4 ^
  --lr_scheduler="constant" ^
  --num_train_epochs=10 ^
  --checkpointing_steps=500 ^
  --report_to=tensorboard
pause
