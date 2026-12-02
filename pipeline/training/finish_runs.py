"""Finish runs that crashed after training: last-epoch eval row + full final test.

For every run folder in $RUN_GROUP that has mlp.pt but no *_test.jsonl log yet:
  - loads the saved (best) MLP + LLM
  - appends the missing "end" row (val loss, gap, judge acc/cov) to its log csv
  - writes log_<ts>_test.jsonl and prints the final test table, exactly like train.py

Usage (repo root, same env vars as the training run):
    MODEL=hrm RUN_GROUP=hrm_count300_3to1 DATA_DIR=count300_3to1_data PROJECTOR=old \
        uv run -m pipeline.training.finish_runs
"""

import csv
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from language_model.mimir import Mimir
from language_model.modelHRM import HRMText
from language_model.qwen import Qwen
from pipeline.training.build_batch import build_batch
from pipeline.training.config import ProjectorTrainConfig
from pipeline.training.feature_dataset import FeatureDataset
from pipeline.training.judge import judge_score, judge_val
from pipeline.training.tests.image_gap import image_gap

if os.environ.get("PROJECTOR", "old") == "new":
    from projector.two_layer_mlp_new import MLP
else:
    from projector.two_layer_mlp_old import MLP

LLMS = {"mimir": Mimir, "qwen": Qwen, "hrm": HRMText}
c = ProjectorTrainConfig()


def matching_log(run_dir: Path) -> Path:
    """The csv created just before the run folder (same run, a few seconds earlier)."""
    run_ts = run_dir.name.split("_", 1)[1]
    logs = sorted(p for p in c.log_dir.glob("log_*.csv") if p.stem[4:] <= run_ts)
    if not logs:
        raise SystemExit(f"no log csv found for {run_dir}")
    return logs[-1]


def mean_loss(llm, mlp, load) -> float:
    total = 0.0
    with torch.no_grad():
        for b in load:
            f = b["features"].to(c.device).float()
            inputs, am, labels, tti = build_batch(b["prompt"], b["caption"], f, llm, mlp, c)
            total += llm.model(inputs_embeds=inputs, attention_mask=am,
                               labels=labels, token_type_ids=tti).loss.item()
    return total / len(load)


def finish(run_dir: Path) -> None:
    log_path = matching_log(run_dir)
    test_path = log_path.with_name(log_path.stem + "_test.jsonl")
    if test_path.exists():
        print(f"skip {run_dir.name}: {test_path.name} already exists")
        return
    print(f"\n=== {run_dir.name}  (log {log_path.name})", flush=True)

    ckpt = torch.load(run_dir / "mlp.pt", map_location=c.device)
    mlp = MLP(c.mlp_out_dim, ckpt["target_rms"], 256).to(c.device)
    mlp.load_state_dict(ckpt["state_dict"])
    llm = LLMS[os.environ.get("MODEL", "mimir")](model_name=str(run_dir / "llm"), device=c.device)
    llm.model.eval(); mlp.eval()

    data_dir = c.eval_dir.parent.parent / f"data-{run_dir.name.split('_')[0]}"
    eval_data, test_data = FeatureDataset(data_dir / "eval"), FeatureDataset(data_dir / "test")
    eval_load = DataLoader(eval_data, batch_size=c.batch_size, shuffle=False)
    test_load = DataLoader(test_data, batch_size=c.batch_size, shuffle=False)

    # missing last-epoch row
    epochs = ckpt["run_info"]["epochs"]
    val = mean_loss(llm, mlp, eval_load)
    v_ok, v_shuf = image_gap(llm, mlp, eval_load, c)
    acc, cov = judge_val(llm, mlp, eval_data, c)
    llm.model.eval(); mlp.eval()  # judge_val switches back to train mode
    with open(log_path, "a", newline="") as f:
        csv.writer(f).writerow([epochs, "end", "", "", "", val, v_shuf - v_ok, acc, cov])
    print(f"epoch {epochs} end: val {val:.4f}  gap {v_shuf - v_ok:+.4f}  judge {acc:.2f}/{cov:.2f}")

    # final test, same as train.py
    test_loss = mean_loss(llm, mlp, test_load)
    t_ok, t_shuf = image_gap(llm, mlp, test_load, c, n_batches=len(test_load))
    results = []
    with torch.no_grad():
        for i in range(len(test_data)):
            if (i + 1) % 10 == 0:
                print(f"test {i + 1}/{len(test_data)}", flush=True)
            s = test_data[i]
            feats = torch.as_tensor(s["features"]).unsqueeze(0).to(c.device).float()
            p_ids, n_head = llm.prompt_ids(s["prompt"])
            txt = llm.embedding(torch.tensor([p_ids], device=c.device))
            img = mlp(feats).to(txt.dtype)
            inputs = torch.cat([txt[:, :n_head], img, txt[:, n_head:]], dim=1)
            gen = llm.generate_and_decode(inputs, max_new_tokens=150)
            a, cv = judge_score(s["caption"], gen, c)
            results.append({"i": i, "prompt": s["prompt"], "reference": s["caption"],
                            "generated": gen, "accuracy": a, "coverage": cv})
    with open(test_path, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in results)

    avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    print(f"final test {run_dir.name}: loss {test_loss:.4f}  gap {t_shuf - t_ok:+.4f}  "
          f"judge {avg([r['accuracy'] for r in results if r['accuracy'] is not None]):.2f}/"
          f"{avg([r['coverage'] for r in results if r['coverage'] is not None]):.2f}  -> {test_path}",
          flush=True)

    del llm, mlp
    torch.cuda.empty_cache()


if __name__ == "__main__":
    runs = sorted(p for p in c.checkpoint_dir.iterdir() if (p / "mlp.pt").exists())
    if not runs:
        raise SystemExit(f"no runs with mlp.pt in {c.checkpoint_dir}")
    for run in runs:
        finish(run)
