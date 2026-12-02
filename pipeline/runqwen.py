import torch
from pathlib import Path
from PIL import Image

from vision_model.model import SigLIP2
from projector.two_layer_mlp_new import MLP

from language_model.qwen import Qwen
from pipeline.utils.image_injection import (insert_special_tokens, inject_patches)

IMAGE_DIR = Path(__file__).resolve().parent.parent / "test_images"

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
vm_model_name = "google/siglip2-base-patch16-256"

MLP_IN_DIM = 768
MLP_HID_DIM = 2048
#MLP_OUT_DIM = 1536                  # Qwen2.5-1.5B
MLP_OUT_DIM = 2560                 # Qwen3-4B

#MLP_norm_scale = 0.026090           # Qwen2.5-1.5B
MLP_norm_scale = 0.021953          # Qwen3-4B
MLP_OUT_TOKENS = 256

vm = SigLIP2(model_name=vm_model_name, device=device)
mlp = MLP(MLP_OUT_DIM, MLP_norm_scale, MLP_OUT_TOKENS).to(device)
llm_model_name ="Qwen/Qwen2.5-1.5B-Instruct"
#llm_model_name = "Qwen/Qwen3-4B"   # Qwen3-4B

llm = Qwen(model_name=llm_model_name, device=device)


prompts = [
    {"role": "user", "content": "Describe the man in the image"}
]

image_files = [
    "annemette.jpeg"
]

images = [Image.open(IMAGE_DIR / name) for name in image_files]

for prompt, image  in zip(prompts, images):
    embedded_prompt = llm.embed(prompt) # [1, 20, 1536]
    embedded_image_patches = vm.embed(image) # [1, 256, 768]
    projected_embedded_patches = mlp(embedded_image_patches)
    combined_embedding = inject_patches(projected_embedded_patches, embedded_prompt)
    prompt_embedding = embedded_prompt

    output = llm.generate_and_decode(combined_embedding)
    print(output)

    output = llm.generate_and_decode(prompt_embedding)
    print(output)
