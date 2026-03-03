"""Serve StableDiffusion v1.5 with FastAPI
* Run: uvicorn diffusion_fastapi:app --host 0.0.0.0 --port 5858 --reload
* Call: curl -o myimage.jpg "http://localhost:5858/txt2img?prompt=outerspace"
"""
from diffusers import AutoPipelineForText2Image
from fastapi import FastAPI
from fastapi.responses import Response
from io import BytesIO
import torch

# https://huggingface.co/runwayml/stable-diffusion-v1-5
diffusion_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
lora_weight: str = "juliensimon/stable-diffusion-v1-5-pokemon-lora"

# Where AutoPipeline will cache the model.
cache_dir: str = "./models/"


# Use GPU if available; otherwise, cpu
if torch.cuda.is_available():
    device: str = "cuda"
    data_type: torch.dtype = torch.float16
elif torch.backends.mps.is_available():
    device = "mps"
    data_type = torch.float32  # MPS는 fp16 불안정
else:
    device: str = "cpu"
    data_type: torch.dtype = torch.float
print(device)
# The auto pipeline automatically detects and loads the model
# https://huggingface.co/docs/diffusers/tutorials/autopipeline#choose-an-autopipeline-for-your-task
# Use_safetensors enables a NSFW filter.
pipeline = AutoPipelineForText2Image.from_pretrained(
    diffusion_model, torch_dtype=data_type, use_safetensors=True, cache_dir=cache_dir
).to(device)
pipeline.load_lora_weights(lora_weight)
# Create the FastAPI app
app = FastAPI()

@app.get("/txt2img")
def txt2img(prompt: str, type1: str, type2: str):
    """Uses a diffusion model to generate and return an image based on the prompt."""
    prompt = f"a pokemon, type is {type1, type2} {prompt.lower()}, no background"
    # Generate the image based on the prompt
    image = pipeline(prompt, num_inference_steps=25).images[0]

    # Convert the PIL Image to bytes in memory
    image_bytes_io = BytesIO()
    image.save(image_bytes_io, format="JPEG")
    image_data = image_bytes_io.getvalue()

    # Indicate that you are returning a JPEG image
    headers = {
        "Content-Type": "image/jpeg",
    }

    # Return the image in a Response object
    # This works with a simple `curl -o myimage.jpg ...`
    return Response(content=image_data, headers=headers)