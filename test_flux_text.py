
import os
# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "4"


import torch
from diffusers import FluxPipeline
from diffusers.utils import load_image
from huggingface_hub import login
from loguru import logger
logger.info("Starting FluxPipeline...")
from dotenv import load_dotenv
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
login(HF_TOKEN)

logger.info("Loading model...")
pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", 
                                    torch_dtype=torch.bfloat16
                        )
pipe.enable_model_cpu_offload()


logger.info("Generating image...")
prompt = "A person in a bright kitchen prepares a fresh salad by washing lettuce, cucumber, and a yellow bell pepper, setting plates and silverware by the sink, putting on gloves, and getting a cutting board and knife ready to cut the vegetables"
image = pipe(
    prompt,
    height=1024,
    width=1024,
    guidance_scale=3.5,
    num_inference_steps=50,
    max_sequence_length=512,
    generator=torch.Generator("cpu").manual_seed(0)
).images[0]

image.save("image.jpg")