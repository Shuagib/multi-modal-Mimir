# Training-recipe remedies for an ignored vision projector (LLaVA-style VLMs)

User setup for reference: frozen SigLIP2-base (256x768) -> 2-layer MLP + RMSNorm -> Qwen3-4B; 1k-10k samples; single stage; MLP lr 1e-4, full LLM lr 1e-5, cosine + warmup, AdamW wd 0.1, batch size 2. Symptoms: loss is the same with shuffled images (gap ~0), val loss rises after epoch 1, LLM-judge 1.7/10.

## Q1. Stage-1 (alignment) and stage-2 recipes in major open recipes

### Takeaway
Almost every LLaVA-family recipe first trains only the projector with the LLM frozen, using a high lr (1e-3 to 2e-3), a large batch (128-256) and about 0.5-1.2M caption pairs for 1 epoch. Only after that do they unfreeze the LLM, at lr about 2e-5 and batch 128. The recipes that skip the alignment stage (Prismatic, Molmo, MM1) all use hundreds of thousands to millions of samples. Molmo also gives the connector a 10x higher lr and a much shorter warmup than the LLM.

### Cited Findings
**LLaVA (v1, 2304.08485)**
- Stage 1: CC-595K (filtered CC3M); vision encoder and LLM frozen, only the projection W trained; lr 2e-3, batch 128, 1 epoch, about 4 h on 8xA100 — [LLaVA paper](https://arxiv.org/html/2304.08485v2)
- The paper calls stage 1 "training a compatible visual tokenizer for the frozen LLM" — [LLaVA paper](https://arxiv.org/html/2304.08485v2)
- Stage 2: vision encoder frozen, projector + LLM trained; lr 2e-5, batch 32, 3 epochs on LLaVA-Instruct-158K (12 epochs for ScienceQA) — [LLaVA paper](https://arxiv.org/html/2304.08485v2)
- Ablation: training on ScienceQA directly without stage-1 pretraining gave 85.81% vs 90.92% with it (-5.11 pts). The authors credit pretraining with aligning features "while preserving the LLM's pre-trained knowledge" — [LLaVA paper](https://arxiv.org/html/2304.08485v2)

**LLaVA-1.5 (2310.03744) + official scripts**
- Table 9, pretrain / finetune: batch 256 / 128; lr 1e-3 / 2e-5; cosine; warmup ratio 0.03 / 0.03; **weight decay 0 / 0**; 1 / 1 epoch; AdamW; DeepSpeed ZeRO-2 / ZeRO-3 — [LLaVA-1.5 paper](https://arxiv.org/html/2310.03744)
- The stage-1 lr of 1e-3 is halved from LLaVA's 2e-3 because of the MLP connector. Data is 558K pairs (LCS-558K) for stage 1 and the 665K mix for stage 2 — [LLaVA-1.5 paper](https://arxiv.org/html/2310.03744)
- `scripts/v1_5/pretrain.sh`: `--tune_mm_mlp_adapter True --learning_rate 1e-3 --per_device_train_batch_size 32 --num_train_epochs 1 --warmup_ratio 0.03`, data `blip_laion_cc_sbu_558k.json` (32 x 8 GPUs = 256) — [pretrain.sh](https://github.com/haotian-liu/LLaVA/blob/main/scripts/v1_5/pretrain.sh)
- `scripts/v1_5/finetune.sh`: loads `--pretrain_mm_mlp_adapter .../mm_projector.bin`, `mlp2x_gelu`, lr 2e-5, per-device batch 16 (x8 = 128), 1 epoch, weight_decay 0, warmup_ratio 0.03, cosine, `group_by_modality_length True` — [finetune.sh](https://github.com/haotian-liu/LLaVA/blob/main/scripts/v1_5/finetune.sh)
- Compute: about 6 h pretrain + about 20 h finetune on 8xA100 — [LLaVA-1.5 paper](https://arxiv.org/html/2310.03744)
- The 2-layer MLP connector improves over v1's linear projection — [LLaVA-1.5 paper](https://arxiv.org/html/2310.03744)

**LLaVA-NeXT**
- Stage 1: 558K, connector only. Stage 2: 760K, full model. Compute 8x20 GPU-h (7B). No lrs given on the blog — [LLaVA-NeXT blog](https://llava-vl.github.io/blog/2024-01-30-llava-next/)

**ShareGPT4V (2311.12793)**
- Pretraining on about 1.2M (1,246K) detailed captions with the vision encoder's latter half (from block 12), projector and LLM all trained at **lr 2e-5**, batch 256, about 4,700 steps — [ShareGPT4V paper](https://arxiv.org/html/2311.12793)
- SFT: 665K LLaVA-1.5 mix with 23K detail samples swapped for ShareGPT4V captions; vision frozen; lr 2e-5, batch 128, about 5,200 steps — [ShareGPT4V paper](https://arxiv.org/html/2311.12793)
- Swapping only 23K high-quality captions into SFT raised LLaVA-1.5-7B MME-P from 1510.7 to 1542.1 and MMBench from 64.3 to 66.8 — [ShareGPT4V paper](https://arxiv.org/html/2311.12793)

**TinyLLaVA (2402.14289)** (small LLMs of 1.1-2.7B, close to the user's scale)
- "Base" recipe: pretraining updates only the connector, lr 1e-3, batch 256, 1 epoch (558K); SFT updates connector + LLM, lr 2e-5, batch 128, 1 epoch (665K) — [TinyLLaVA paper](https://arxiv.org/html/2402.14289)
- "Share" recipe: the connector is initialized from the base-recipe pretrained connector, then everything except the first 12 ViT layers trains at lr 2e-5. The authors link the larger trainable set to a significant POPE (hallucination) decline in small models — [TinyLLaVA paper](https://arxiv.org/html/2402.14289)

**Cambrian-1 (2406.16860)**
- Adapter pretraining data of 0M vs 0.5M (LLaVA 558K) vs 1.2M (ShareGPT4V-PT) before 737K instruction tuning: "more adapter data further improves results" (Finding 3), so two-stage training helps — [Cambrian-1 paper](https://arxiv.org/html/2406.16860)
- Unfreezing the vision encoder is "widely beneficial" at 1.2M + 737K scale (Finding 4) — [Cambrian-1 paper](https://arxiv.org/html/2406.16860)

**Molmo / PixMo (2409.17146)**
- Molmo skips a connector-only stage and pretrains all parameters on PixMo-Cap (712k images, 1.3M captions/transcripts). Instead of an alignment stage, the connector gets a higher lr and a shorter warmup so it adapts quickly early on — [Molmo paper](https://arxiv.org/html/2409.17146)
- 7B-D pretraining: lr **connector 2e-4, ViT 6e-6, LLM 2e-5**; warmup **200 steps for the connector vs 2000 for ViT/LLM**; batch 128; 22.3k steps; cosine to 10% of peak; AdamW (0.9, 0.95), eps 1e-6 — [Molmo paper](https://arxiv.org/html/2409.17146)
- 7B-D fine-tuning: ViT 5e-6, connector 5e-6, LLM 1e-5; warmup 200 each; batch 256; 30k steps — [Molmo paper](https://arxiv.org/html/2409.17146)

**MM1 (2403.09611)**
- Pretraining is fully unfrozen, but at large scale: batch 512 sequences, 200k steps (about 400B tokens), LLM peak lr 4e-5 (7B), wd 0.1 x lr, 2,000 warmup steps; **the randomly initialized connector uses a fixed lr of 8e-5** — [MM1 paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2403.09611)
- Connector type has "negligible" impact. Visual token count and resolution matter most — [MM1 paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2403.09611)
- SFT: everything unfrozen, 10k steps, batch 256, AdaFactor, lr 1e-5 — [MM1 paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2403.09611)

**Idefics2 (2405.02246)**
- Pretraining uses about 1.5B images / 225B tokens, batch 2,048, lr 1e-4 — [Idefics2 paper](https://arxiv.org/html/2405.02246)

**BLIP-2 / MiniGPT-4**
- BLIP-2 freezes both the image encoder and the LLM and trains only a lightweight Q-Former, in two stages (representation learning, then generative learning from the frozen LLM) — [BLIP-2 abstract](https://arxiv.org/abs/2301.12597)
- MiniGPT-4 freezes the visual encoder and Vicuna and trains one projection layer. After stage-1 caption pretraining alone, it produced "unnatural language outputs (e.g., repetition and fragmentation)", which a second stage on a small curated detailed-description set fixed — [MiniGPT-4 abstract](https://arxiv.org/abs/2304.10592)

### Inferences
- The user's settings sit far outside every published recipe. The projector lr (1e-4) is 10-20x lower than LLaVA's stage-1 1e-3/2e-3. Batch 2 is 64-128x smaller than 128-256. Data is 50-500x less than 558K. And the LLM is unfrozen from step 0 without the projector-specific lr boost and short warmup that Molmo and MM1 rely on when they skip alignment.
- LLaVA-1.5 uses weight decay 0 in both stages. wd 0.1 on a small projector at low lr may further suppress its weights. This is my inference and was not tested in the sources.

### Gaps
- MiniGPT-4's stage sizes (about 5M stage-1 pairs, about 3,500 stage-2 pairs) are commonly quoted, but the abstract I fetched did not state them, so they are unverified here.
- BLIP-2's 129M-image pretraining size was not confirmed from the abstract.
- Cambrian-1's stage-wise lrs and batch sizes were not found in the parts of the paper I read.

## Q2. Prismatic VLMs: single-stage vs two-stage, and frozen vs fine-tuned components

### Takeaway
Prismatic found the projector-only alignment stage unnecessary, and dropping it saves 20-25% of compute. That result comes from about 665K+ instruction examples, batch 128, 2 epochs and full LLM fine-tuning at 2e-5. It does not show that single-stage training works at 1-10k samples.

### Cited Findings
- Multi-stage = align (projector only, vision + LM frozen) then finetune (projector + LM, vision frozen). "Including the explicit projector pretraining stage is unnecessary" (single-stage improves the aggregate score, p=0.00558). Eliminating it "saves 20-25% of training cost" and removes the need for caption-only data — [Prismatic paper](https://arxiv.org/html/2402.07865v2)
- Single-stage hyperparameters (7B/13B): batch 128, lr 2e-5, AdamW, wd 0.1, max grad norm 1.0, warmup ratio 0.03 + cosine. In their multi-stage comparison, the align stage used batch 256 and lr 1e-3 — [Prismatic paper](https://arxiv.org/html/2402.07865v2)
- "Finetuning the visual backbone significantly degrades performance" (p=0.00381), especially on localization tasks (RefCOCO, OCID-Ref) — [Prismatic paper](https://arxiv.org/html/2402.07865v2)
- A single epoch showed "severe underfitting". Two epochs gave a significant gain (p=0.00496), then performance plateaued — [Prismatic paper](https://arxiv.org/html/2402.07865v2)
- Image diversity matters: adding LRV-Instruct helped more than LVIS-Instruct-4V — [Prismatic paper](https://arxiv.org/html/2402.07865v2)
- Removing 40K language-only ShareGPT data "only slightly improves" scores (p=0.137). The authors keep it for safety, not for preventing forgetting — [Prismatic paper](https://arxiv.org/html/2402.07865v2)
- Code: [TRI-ML/prismatic-vlms](https://github.com/TRI-ML/prismatic-vlms)

### Inferences
- The single-stage result depends on the LLM seeing hundreds of thousands of grounded image-dependent examples, so the visual pathway gets strong gradient signal before the LLM can overfit to the text. At 1-10k samples with batch 2, the LLM can lower loss by memorizing captions or using language priors long before a 1e-4 projector learns anything. That matches the user's zero shuffled-image gap and rising val loss.
- Prismatic's "2 epochs" plateau was measured at about 665K samples. On 1-10k samples, overfitting after epoch 1 (as observed) is expected with a fully unfrozen 4B LLM.

### Gaps
- In the sections I read, Prismatic does not report a frozen-LLM vs fine-tuned-LLM comparison or any LoRA experiment.

## Q3. How many image-text pairs a projector needs to align; small-data (≤10k) VLM training

### Takeaway
No primary source I found shows a LLaVA-style generative projector aligning from scratch with ≤10k pairs. Every alignment stage I found uses 0.5M or more pairs, and more adapter data keeps helping (Cambrian-1). Subsampling studies only reach down to about 30% of 665K (about 200K). The small-data successes (MiniGPT-4 stage 2, ShareGPT4V's 23K swap) all start from a projector that was already aligned on large data.

### Cited Findings
- LLaVA 595K, LLaVA-1.5 / LLaVA-NeXT 558K, ShareGPT4V 1.2M, Cambrian 1.2M, Molmo 712k images / 1.3M captions — see the Q1 sources ([LLaVA](https://arxiv.org/html/2304.08485v2), [LLaVA-1.5](https://arxiv.org/html/2310.03744), [Cambrian-1](https://arxiv.org/html/2406.16860), [Molmo](https://arxiv.org/html/2409.17146))
- Cambrian-1: 0M < 0.5M < 1.2M adapter data, each step improving results — [Cambrian-1](https://arxiv.org/html/2406.16860)
- LLaVA-1.5 data efficiency: randomly subsampling the SFT mix to 50% keeps >98% of full performance, and performance is steady from 50% down to 30%. This is stage 2 with a pre-aligned projector — [LLaVA-1.5 paper](https://arxiv.org/html/2310.03744)
- MiniGPT-4 shows a tiny curated second stage fixing output quality, but only after large-scale projection-layer pretraining — [MiniGPT-4 abstract](https://arxiv.org/abs/2304.10592)
- Low-data contrastive alignment (not generative) with frozen unimodal models and only a trained projection exists: ShareLock trains a projection on frozen vision + frozen LLM features and reports frozen LLM features help in low-data regimes — [ShareLock (2410.07173)](https://arxiv.org/pdf/2410.07173). Related: [FLAME (2411.11927)](https://arxiv.org/pdf/2411.11927), [Frozen unimodal encoders, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Maniparambil_Harnessing_Frozen_Unimodal_Encoders_for_Flexible_Multimodal_Alignment_CVPR_2025_paper.pdf), which uses about 20M pairs. I did not check these papers' exact numbers in full.

### Inferences
- The practical options are (a) get more alignment captions: LCS-558K, ShareGPT4V-PT and PixMo-Cap are public, and even 50-100k would be a large step up; (b) start from a projector already trained for the same encoder/LLM pair, if one exists; or (c) at 1-10k, freeze the LLM and train only the projector at a high lr for many epochs, watching the shuffled-image gap. Option (c) is inferred from the recipes above, not from a published ≤10k study.

### Gaps
- I found no primary paper that measures the minimum number of pairs for MLP-projector alignment to a frozen generative LLM, and no paper that trains a LLaVA-style generative VLM end-to-end on ≤10k samples.

## Q4. Learning-rate imbalance between projector and LLM, warmup, and fine-tuning the LLM too early

### Takeaway
Published recipes give the new projector a much higher lr than the LLM: 50-100x when they are trained in separate stages (1e-3 or 2e-3 vs 2e-5), and 2-10x when trained jointly (MM1 8e-5 vs 4e-5; Molmo 2e-4 vs 2e-5). The joint recipes also give the connector a shorter warmup. LLaVA's own ablation, along with MiniGPT-4 and TinyLLaVA's observations, links unfreezing early or broadly to lost LLM knowledge or more hallucination.

### Cited Findings
- Stage-1 projector lr 2e-3 (LLaVA) and 1e-3 (LLaVA-1.5, TinyLLaVA, Prismatic multi-stage) vs 2e-5 for the LLM in stage 2 — [LLaVA](https://arxiv.org/html/2304.08485v2), [LLaVA-1.5](https://arxiv.org/html/2310.03744), [Prismatic](https://arxiv.org/html/2402.07865v2)
- Molmo joint pretraining: connector 2e-4 (10x the LLM's 2e-5) with a 200-step warmup vs 2000 steps for the LLM/ViT, chosen explicitly in place of a separate alignment stage — [Molmo](https://arxiv.org/html/2409.17146)
- MM1: the randomly initialized connector gets a fixed lr of 8e-5 while the 7B LLM peaks at 4e-5 — [MM1](https://ar5iv.labs.arxiv.org/html/2403.09611)
- Warmup ratio 0.03 + cosine is standard in LLaVA-1.5 and Prismatic — [LLaVA-1.5](https://arxiv.org/html/2310.03744), [Prismatic](https://arxiv.org/html/2402.07865v2)
- Skipping alignment before tuning the LLM cost 5.11 pts on ScienceQA. LLaVA credits pretraining with "preserving the LLM's pre-trained knowledge" — [LLaVA](https://arxiv.org/html/2304.08485v2)
- Idefics2: fully unfreezing the backbones in a fully autoregressive VLM led to "training divergences", and the authors were "not successful in stabilizing the training even by aggressively lowering the learning rate" — [Idefics2](https://arxiv.org/html/2405.02246)
- TinyLLaVA ties more trainable parameters in small LLMs to more hallucination (POPE drop) — [TinyLLaVA](https://arxiv.org/html/2402.14289)
- Recent analyses locate visual ignorance or language-prior dominance in the LLM rather than the projector: task signal survives the projector, but the LLM's language priors override it — [Hidden in plain sight (2506.08008)](https://www.alphaxiv.org/abs/2506.08008); [Diagnosing Visual Ignorance (2606.06890)](https://arxiv.org/html/2606.06890v1). These are secondary to the training-recipe question, and I read them only through search snippets.
- The LLaVA codebase supports a separate `mm_projector_lr` (2e-5 in the LoRA script) — [finetune_lora.sh](https://github.com/haotian-liu/LLaVA/blob/main/scripts/v1_5/finetune_lora.sh)

### Inferences
- The user's projector:LLM lr ratio is 10:1 (1e-4 vs 1e-5) under a single shared warmup. That roughly matches Molmo's ratio, but Molmo had about 2.8M sample-steps (128 x 22.3k) and a connector-specific short warmup. With batch 2 and ≤10k samples, the projector gets very few effective updates, while the LLM can minimize loss through text priors alone.
- A likely remedy: stage 1 with the LLM frozen, projector only, lr 1e-3, wd 0, small warmup, effective batch 32-256 via gradient accumulation, many epochs on the small set, early stopping on the shuffled-vs-correct loss gap. Then stage 2 with LoRA or a low LLM lr. This is inferred from the recipes, not tested on this setup.

### Gaps
- I found no controlled published ablation that sweeps the projector:LLM lr ratio, or the projector warmup length, specifically.

## Q5. LoRA vs full fine-tuning for small-data VLM training

### Takeaway
The LLaVA-1.5 LoRA recipe (r=128, alpha=256, LLM-LoRA lr 2e-4, projector lr 2e-5) is a standard alternative to full fine-tuning. Idefics2 found LoRA on the backbones stabilizes training where full unfreezing diverged. I found no primary small-data (≤10k) head-to-head comparison.

### Cited Findings
- LLaVA-1.5 `finetune_lora.sh`: lora_r 128, lora_alpha 256, learning_rate 2e-4, mm_projector_lr 2e-5, per-device batch 16, 1 epoch, wd 0, warmup 0.03 — [finetune_lora.sh](https://github.com/haotian-liu/LLaVA/blob/main/scripts/v1_5/finetune_lora.sh)
- Idefics2: LoRA on the pretrained backbones plus full training of new parameters gave stable training. The fully autoregressive average rose from 60.3 to 69.5 (+9.2). LoRA merges back at no inference cost — [Idefics2](https://arxiv.org/html/2405.02246)
- TinyLLaVA does not compare LoRA with full fine-tuning — [TinyLLaVA](https://arxiv.org/html/2402.14289)
- Prismatic: in the sections I read, no LoRA comparison — [Prismatic](https://arxiv.org/html/2402.07865v2)

### Inferences
- With 1-10k samples and a 4B LLM, full fine-tuning at 1e-5 from step 0 gives the LLM capacity to memorize text (val loss rising after epoch 1). A frozen LLM, or LoRA added only after the projector is aligned, limits that. This is an inference.

### Gaps
- I found no primary paper comparing LoRA and full LLM fine-tuning for VLMs at ≤10k samples. General LLM work on LoRA and forgetting was not checked.
