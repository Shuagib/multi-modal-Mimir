"""Run a trained Mimir model on a few images from the command line (no web UI).

From the repo root on UCloud:
  PYTHONPATH=. uv run --with "transformers==5.24.1" python \
    pipeline/training/plots/long_runs/new_runs/ask_images.py \
    $(ls -d pipeline/training/model_saves/256-tokens_count300_3to1/10k_*) \
    "path/to/annemette.png::Describe the image." \
    "path/to/cows.png::How many cows are there?" \
    "path/to/shuggi.png::What is the person holding?"

Each argument after the run folder is  image::prompt.  Answers are printed and saved
to qualitative.txt next to this script.
"""
import os
import sys
from pathlib import Path

import torch
from PIL import Image

from language_model.mimir import Mimir
from pipeline.training.config import ProjectorTrainConfig
from vision_model.model import SigLIP2

if os.environ.get("PROJECTOR", "old") == "new":
    from projector.two_layer_mlp_new import MLP
else:
    from projector.two_layer_mlp_old import MLP

MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "200"))
OUT = Path(__file__).with_name("qualitative.txt")


def load(run: Path, c: ProjectorTrainConfig):
    llm = Mimir(model_name=str(run / "llm"), device="cpu")
    llm.model.to(torch.bfloat16).to(c.device).eval()
    ck = torch.load(run / "mlp.pt", map_location=c.device, weights_only=False)
    out_dim = ck["state_dict"]["layer2.weight"].shape[0]  # 1536 Mimir, 2560 Qwen
    mlp = MLP(out_dim, ck["target_rms"], 256)
    mlp.load_state_dict(ck["state_dict"])
    mlp.to(c.device).eval()
    vm = SigLIP2(model_name=c.vision_model_name, device=c.device)
    return llm, mlp, vm


@torch.no_grad()
def ask(llm, mlp, vm, c, image: Image.Image, prompt: str) -> str:
    feats = vm.embed(image.convert("RGB")).to(c.device).float()
    p_ids = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True, return_tensors="pt")["input_ids"].to(c.device)
    txt = llm.embedding(p_ids)
    img = mlp(feats).to(txt.dtype)
    inputs = torch.cat([txt[:, :4], img, txt[:, 4:]], dim=1)  # same layout as training
    return llm.generate_and_decode(inputs, max_new_tokens=MAX_NEW_TOKENS)


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    run = Path(sys.argv[1])
    jobs = []
    for arg in sys.argv[2:]:
        if "::" not in arg:
            sys.exit(f"expected image::prompt, got {arg!r}")
        path, prompt = arg.split("::", 1)
        if not Path(path).is_file():
            sys.exit(f"image not found: {path}")
        jobs.append((path, prompt))

    c = ProjectorTrainConfig()
    llm, mlp, vm = load(run, c)
    lines = [f"model: {run.name}\n"]
    for path, prompt in jobs:
        answer = ask(llm, mlp, vm, c, Image.open(path), prompt)
        block = f"== {path}\nprompt: {prompt}\noutput: {answer}\n"
        print(block, flush=True)
        lines.append(block)
    OUT.write_text("\n".join(lines))
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
