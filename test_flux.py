
import os



import torch
from diffusers import FluxPipeline
from diffusers.utils import load_image
from huggingface_hub import login
from loguru import logger
from dotenv import load_dotenv
load_dotenv()
prompt = "A person in a bright kitchen prepares a fresh salad by washing lettuce, cucumber, and a yellow bell pepper, setting plates and silverware by the sink, putting on gloves, and getting a cutting board and knife ready to cut the vegetables"
# prompt = "a woman cutting lettuce"
logger.info("Starting FluxPipeline...")
login(os.getenv("HF_TOKEN"))
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    # device_map="balanced",
    torch_dtype=torch.bfloat16 
).to("cuda")

logger.info("Loading input image...")
image = load_image("images/shomei.png")
# image = load_image("images/purple_woman.png").resize((1024, 1024))


logger.info("Loading IP adapter...")
pipe.load_ip_adapter(
    "XLabs-AI/flux-ip-adapter",
    weight_name="ip_adapter.safetensors",
    image_encoder_pretrained_model_name_or_path="openai/clip-vit-large-patch14"
)
pipe.set_ip_adapter_scale(1.0)

logger.info("Generating image with IP adapter...")
image = pipe(
    width=1024,
    height=1024,
    prompt=prompt,
    guidance_scale=3.5,
    negative_prompt="lowres, blurry, out of focus",
    true_cfg_scale=4.0,
    num_inference_steps=50,
    max_sequence_length=512,
    generator=torch.Generator().manual_seed(4444),
    ip_adapter_image=image,
).images[0]


logger.info("Saving output image...")
image.save('flux_ip_adapter_output.jpg')
