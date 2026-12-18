# Loss-level and architecture-level remedies that force VLMs to use visual tokens

Setup being diagnosed: frozen SigLIP2-base (256 x 768) -> 2-layer MLP + RMSNorm -> Qwen3-4B, 1k-10k samples. Symptom: the loss with a shuffled image equals the loss with the correct image (the image is ignored), and the model overfits after epoch 1.

Note on sourcing: claims marked "[not re-fetched]" come from well-known primary papers that were not reopened in this session. The report writer should treat their specific numbers with care.

## 1. Auxiliary alignment losses and losses that penalise ignoring the image (training-time)

### Takeaway
The best-evidenced training-time losses that directly target "the model predicts equally well without the image" are counterfactual-image objectives:
- mDPO's conditional preference term (the same answer must score higher with the real image than with a corrupted one).
- M3ID+DPO (prefer image-grounded continuations over continuations generated with the image masked).

ROSS (latent reconstruction of the image from the LLM's visual outputs) and CG-VLM-style patch-token contrastive losses are the main auxiliary alignment losses. ROSS gives large gains on vision-centric benchmarks but needs a VAE teacher and a denoiser. Contrastive alignment is cheap and is claimed to be data-efficient.

### Cited Findings
**ROSS (Reconstructive Visual Instruction Tuning, arXiv 2410.09575)**
- Adds L_visual to the usual text loss: L_Ross = L_text + L_visual. The LLM's outputs at visual-token positions condition a small transformer denoiser, which predicts the noise added to latents from a frozen KL-16 VAE encoder. The paper states no weighting coefficient. — [ROSS](https://arxiv.org/html/2410.09575)
- Target ablations:
  - Latent targets beat raw-pixel regression, which gives little useful supervision.
  - KL-16 VAE latents beat DINOv2, DEiT-III and EVA02-CLIP features, and beat a VQ-16 tokenizer.
  - Denoising beats plain MSE regression, although plain MSE regression to KL-16 already beats the baseline.
  - The denoiser's self-attention is said to be crucial; its parameter count is said not to be the key factor.
  — [ROSS](https://arxiv.org/html/2410.09575)
- Hyperparameters:
  - Stage I: LR 1e-3, projector + denoiser trained, global batch 256.
  - Stage II: LR 2e-5, LLM also trained, batch 128.
  - Both stages: AdamW, cosine schedule, warmup 0.03, bf16, 1 epoch.
  - The paper does not state the denoiser's size or the number of diffusion steps.
  — [ROSS](https://arxiv.org/html/2410.09575)
- Gains:
  - Ablation on Cambrian-737K data: POPE 86.2 -> 87.6, HallusionBench 55.1 -> 58.0, MMVP 32.0 -> 38.7, ChartQA 30.9 -> 40.4.
  - Qwen2-7B + CLIP: MMVP 29.3 -> 42.0.
  - Qwen2-7B + SigLIP: MMVP 40.7 -> 49.3.
  - Note: the paper's table and text disagree on the Ross-7B HallusionBench and MMVP numbers (57.1/56.7 in the table vs 57.3/54.7 in the text).
  — [ROSS](https://arxiv.org/html/2410.09575)
- Mechanism evidence: ROSS increases the last token's attention to visual tokens on MMVP. Mean attention rises from 2.03e-4 to 2.36e-4, which is significant (p ~ 1.3e-7). — [ROSS](https://arxiv.org/html/2410.09575)

**mDPO (arXiv 2406.11839): conditional preference on a corrupted image**
- Diagnosis: DPO trained with all images removed ("DPO (No Image)") performs about the same as DPO with images on MMHalBench. The authors call this the "unconditional preference" problem: the model learns preferences from text and ignores the image. — [mDPO](https://arxiv.org/html/2406.11839)
- Loss: L = L_DPO + L_CoPO + L_AncPO.
  - L_CoPO keeps the chosen response y_w fixed and requires a higher reward under the real image m_w than under a corrupted image m_l.
  - L_AncPO keeps the chosen response's reward above an anchor δ (δ = 0).
  - Default corruption: randomly crop away 0-20% of the image. Cropping 20-50% is slightly worse. A random unrelated image is "too easy" a negative.
  — [mDPO](https://arxiv.org/html/2406.11839)
- Hyperparameters: 10K preference pairs, 3 epochs, batch 32, LR 1e-5 (cosine, 0.1 warmup), β = 0.1, LoRA r = 64 / α = 128. Base models were Bunny-3B and LLaVA-1.5-7B. — [mDPO](https://arxiv.org/html/2406.11839)
- Gains, Bunny-3B (base -> DPO -> mDPO):
  - MMHalBench score: 2.11 -> 2.28 -> 2.96.
  - Object HalBench CHAIRs: 43.0 -> 44.3 -> 27.0.
  - AMBER HalRate: 64.9 -> 58.9 -> 37.7.
  - Ablation: removing CoPO drops the MMHal score to 2.36.
  — [mDPO](https://arxiv.org/html/2406.11839)

**M3ID / M3ID+DPO (arXiv 2403.14003): mutual-information framing**
- Reliance on the image falls as generation gets longer, and this decline correlates with hallucination. — [M3ID](https://arxiv.org/abs/2403.14003)
- Label-free DPO pairs:
  - Chosen: a caption decoded with M3ID.
  - Rejected: the same first sentence, continued by the model with the image tokens masked.
  - Training: 10K pairs, 5 epochs, LoRA r = 64, β = 0.1, LR 2e-5.
  — [M3ID](https://arxiv.org/html/2403.14003)
- LLaVA-13B results:
  - COCO CHAIRi: 7.4 (baseline) -> 5.5 (M3ID) -> 5.3 (M3ID+DPO).
  - POPE accuracy: 63.8 -> 77.5 -> 79.2.
  — [M3ID](https://arxiv.org/html/2403.14003)

**Contrastive alignment of projected tokens**
- CG-VLM (arXiv 2311.17945) combines a contrastive loss with the generative loss. The contrastive loss aligns pooled image-patch features (after the adapter) with the LLM's text-token embeddings, not whole images with sentences. Claim: "using only 10% instruction tuning data, we reach 95% performance of ... LLaVA" on ScienceQA-Image. The abstract gives no loss weight. — [CG-VLM](https://arxiv.org/abs/2311.17945)
- arXiv 2505.17316 finds that caption-loss-trained projectors give "weak and coarse" patch-level alignment. Its "patch-aligned training" reports about +16% on referring grounding, +4% on QA and +3% on instruction benchmarks. The loss formulation is not in the abstract. — [Patch-aligned](https://arxiv.org/abs/2505.17316)
- Counterpoint: arXiv 2610.18598 ("Rethinking Projector Training") finds that projector alignment is coarse and saturates early. 10-20% of the caption data recovers most of the gains. A training-free optimal-transport initialisation (PORTAL), built from per-modality statistics, matches 558K-pair training on average. — [Rethinking Projector Training](https://arxiv.org/abs/2610.18598)
- BLIP-2 Q-Former [not re-fetched]: stage 1 trains 32 learned queries with ITC (contrastive), ITM (image-text matching with hard negatives) and ITG (image-grounded generation) against a frozen image encoder. Stage 2 connects the queries to a frozen LLM with an LM loss. — [BLIP-2](https://arxiv.org/abs/2301.12597)

### Inferences
- The user's diagnostic (shuffled-image loss equals correct-image loss) is the supervised-learning counterpart of mDPO's "DPO (No Image)" finding. The cheapest direct fix is a counterfactual term inside SFT. One option is a hinge, max(0, m - (CE(y | shuffled or corrupted image) - CE(y | true image))), or a DPO-style log-sigmoid on the same likelihood gap. This costs one extra forward pass per batch. It is an adaptation of mDPO's CoPO; no paper reports it in exactly this SFT form.
- Use hard negatives (mild crops, or another image from the same domain) rather than random images. mDPO found random images too easy. For counting data, images with different counts make natural hard negatives.
- An ITC-style InfoNCE loss between mean-pooled projected tokens and the mean-pooled Qwen3 embeddings of the caption is cheap: no new modules beyond optional pooling heads. CG-VLM claims it is data-efficient, which fits 1k-10k samples.
- ROSS is the most "architecture-heavy" option. It needs a frozen VAE encoder, latents precomputed once, and a small denoiser. It is still feasible here because the targets can be cached, but it is the most work. A cheap partial version would regress the frozen SigLIP features themselves from the LLM's outputs at visual positions. ROSS reports that regressing semantic features (DINOv2/EVA-CLIP) is weaker than KL-16 latents, though they still served as targets.
- A training-free OT initialisation (PORTAL) could make the projector produce in-distribution embeddings from step 0. That matters when there is too little data to learn the alignment.

### Gaps
- CG-VLM's exact loss weight and temperature, and patch-aligned training's loss formula: only abstracts were read.
- No paper found applies a counterfactual "shuffled-image margin" loss inside plain SFT at 1k-10k scale. Expected gains there are unverified.
- ROSS's denoiser size and number of diffusion steps are not stated in the parts of the paper that were read.

## 2. Text-side tricks (caption-only alignment, dropping or making prompts uninformative)

### Takeaway
The standard tool is a projector-only, caption-only alignment stage: LLaVA-1.5 uses LR 1e-3, 1 epoch, a frozen LLM, a near-empty prompt, and loss only on the caption. The caption cannot be predicted from a prompt that carries no information, so the gradient has to flow through the visual tokens. However, Prismatic found that a single stage was as good as or better than two stages at scale. The case for the caption stage at tiny scale rests on inference, not a published ablation.

### Cited Findings
- LLaVA-1.5 pretraining recipe:
  - Only `mm_mlp_adapter` (mlp2x_gelu) is tuned.
  - LR 1e-3, 1 epoch, weight decay 0, warmup ratio 0.03, cosine schedule, per-device batch 32.
  - Data: blip_laion_cc_sbu_558k captions.
  — [LLaVA pretrain.sh](https://raw.githubusercontent.com/haotian-liu/LLaVA/main/scripts/v1_5/pretrain.sh)
- Prismatic VLMs:
  - Single-stage training (skipping projector-only alignment) improved aggregate performance (p = 0.0056) and saved 20-25% of compute.
  - 2 epochs significantly beat 1 epoch, which showed "severe underfitting"; performance plateaued after 2 epochs.
  - Base and instruct LLMs did not differ significantly, but instruct LLMs were more verbose and more hallucination-prone.
  — [Prismatic](https://arxiv.org/html/2402.07865)
- Idefics2 computes loss only on answer tokens during instruction tuning. It uses NEFTune noise and random image-resolution scaling against overfitting. — [Idefics2](https://arxiv.org/html/2405.02246)
- Blind-baseline literature: a language-only "blind" model can sometimes beat prior SOTA on VLM benchmarks (Lin et al., ICML 2024). VLMs often side with the text when image and text conflict (arXiv 2503.02199). This shows how far QA data can be answered from priors alone. — [Lin et al. 2306.01879](https://arxiv.org/abs/2306.01879); [Deng et al. 2503.02199](https://arxiv.org/pdf/2503.02199v1)

### Inferences
- With QA and counting data, much of the answer distribution can be learned from the question alone. For example, counts cluster at small numbers and yes/no questions have base rates. That alone can produce the "shuffled loss = correct loss" symptom. A useful diagnostic is to train a text-only model on the same data and compare its loss with the VLM's.
- Practical text-side steps:
  - Run a caption-only stage first, with a fixed or empty prompt, projector only, and LLM frozen (LLaVA-style LR 1e-3).
  - Compute loss only on answer tokens.
  - Balance answer distributions so that the prior is uninformative: equalise yes/no and counts.
  - Randomly drop or paraphrase prompt text so that the prompt template cannot serve as a predictor.
- Prismatic's single-stage result comes from roughly 600K+ examples. It may not hold at 1k-10k, where a frozen-LLM stage is a strong regulariser.

### Gaps
- No primary source found that ablates "prompt dropout" or "uninformative prompt" as an explicit training technique for grounding.
- No source found that uses image/modality dropout specifically as a VLM training regulariser (search returned only diagnostics).

## 3. Visual token tricks (pooling, pixel-unshuffle, C-Abstractor, LDP) and token count

### Takeaway
Reducing 256 tokens to 64 is cheap and well supported. Options include 2x2 pixel-unshuffle (InternVL), 2x2 average pooling plus a depthwise conv (MobileVLM LDPv2), and a conv-based C-Abstractor (Honeybee). Idefics2 found no gain above 64 tokens with a learned resampler. Honeybee shows that locality-preserving conv projectors beat both linear and resampler projectors at equal token count. Fewer tokens give a smaller, denser input to align, but very few tokens hurt fine-grained tasks.

### Cited Findings
- InternVL 1.5 uses pixel shuffle to cut visual tokens to a quarter (a 448px tile goes 1024 -> 256), followed by a randomly initialised MLP. The paper gives no ablation of this choice. — [InternVL 1.5](https://arxiv.org/html/2404.16821)
- MobileVLM V2 LDPv2: two 1x1 convs with GELU, then 2x2 average pooling (576 -> 144), then a depthwise-conv PEG with a skip connection.
  - 6.32M params, vs 18.94M for LDPv1; average score 64.2 vs 62.8 for LDPv1.
  - Pretraining: projector LR 1e-3, LLM LR 2e-5, AdamW, no weight decay, warmup 0.03, frozen CLIP encoder.
  — [MobileVLM V2](https://arxiv.org/html/2402.03766)
- Honeybee C-Abstractor: L ResNet blocks (final model L = 3, with squeeze-excitation), adaptive average pooling to any square token count, then L more ResNet blocks.
  - Spatial-understanding AvgN: at 144 tokens, C-Abstractor 53.5 vs resampler 43.9; at 256 tokens, C-Abstractor 56.3 vs linear 52.6 vs resampler 45.6.
  - Token scaling: 64 -> 69.5, 144 -> 70.6, 256 -> 71.6, 400 -> 72.3. Step time rises from 1.65 s to 4.15 s.
  - Projector pretraining: LR 3e-4, weight decay 0.01, batch 256, AdamW (0.9, 0.98), gradient clip 1.0, 2000 warmup steps.
  — [Honeybee](https://arxiv.org/html/2312.06742)
- Idefics2: a Perceiver resampler cutting 729 -> 64 tokens raised the average score by 8.5 points. 64 tokens (71.7) was as good as 128 (71.2), and there was no gain above 64. — [Idefics2](https://arxiv.org/html/2405.02246)

### Inferences
- For 256 SigLIP2 patches (a 16x16 grid), a 2x2 pixel-unshuffle gives 64 tokens of 3072 dims, which then go through the existing MLP. This is a few lines of code and has no new hyperparameters. A 2x2 average pool plus a depthwise conv (LDPv2) is equally cheap.
- Fewer tokens mean fewer projector outputs for the LLM to "explain", and fewer sequence positions where attention can sink. Counting, however, is a fine-grained, spatial task. Honeybee's data shows that locality preservation (conv) matters there and that performance drops at low token counts. Ablate 64 vs 256 for the counting split specifically.
- Token reduction alone does not create an incentive to use the image. Pair it with a loss from section 1.

### Gaps
- No paper directly measures "token count vs ease of alignment" in a 1k-10k sample regime.
- Exact pixel-shuffle hyperparameters and ablations for Idefics3 / InternVL2 were not checked.

## 4. Inference-time remedies (do not fix training)

### Takeaway
VCD, PAI and M3ID are training-free. They amplify the image's contribution at decoding time by contrasting against a distorted or absent image, or by boosting attention to image tokens. They help only if the model has some visual signal to amplify. If the image-conditioned and image-free logits are already equal (the user's symptom), the contrast term is roughly zero and these methods cannot help. Use them after training is fixed.

### Cited Findings
**VCD (arXiv 2311.16922)**
- Formula: p = softmax[(1 + α)·logit(y | v, x) − α·logit(y | v′, x)], where v′ is the image corrupted with Gaussian noise.
- Adaptive plausibility: keep only tokens whose probability is at least β times the maximum.
- Defaults: α = 1, β = 0.1, γ = 0.1. Noise steps T = 999 for POPE and 500 for MME.
- Gains: LLaVA-1.5 POPE (COCO random) accuracy 83.29 -> 87.73; up to +5.8 accuracy / +7.4 F1 overall.
- Stated limitation: only basic Gaussian noise was tested.
— [VCD](https://arxiv.org/html/2311.16922)

**PAI (arXiv 2407.21771)**
- Attention boost: Ã ← Ã + α·|Ã| on image-token logits before the softmax, applied only in layers chosen by a "layer prior". α = 0.5 for LLaVA, 0.6 for Shikra and 0.2 for MiniGPT-4.
- Image-free subtraction: p = γ·p(y | img, ...) − (γ − 1)·p(y | no img, ...), with γ = 1.1 (1.1-1.2 is most stable).
- Gains: LLaVA CHAIR_S 46.6 -> 24.8 (greedy). Single-turn POPE gains are small (84.76 -> 85.82).
- Describes "text inertia": the model keeps producing the same hallucinated object even when the image is removed.
— [PAI](https://arxiv.org/html/2407.21771)

**M3ID (arXiv 2403.14003)**
- Decoding rule: l* = l_c + 1[max(l_c) < log α]·((1 − γ_t)/γ_t)·(l_c − l_u), with γ_t = exp(−λt).
- Settings: λ = 0.02 (tuned over {0.001, ..., 0.03}), α = 0.3.
- The correction grows over generation steps to counter the fading visual reliance. λ = 0.1 overcompensates.
— [M3ID](https://arxiv.org/html/2403.14003)

### Inferences
- These methods are cheap to add: one extra forward pass per decoding step with a blank, noised or shuffled image. The PMI quantity l_c − l_u is also a useful training-time diagnostic. Log the mean of log p(y | image) − log p(y | shuffled image) per batch; it should rise above 0 during training.
- Because the user's symptom is l_c ≈ l_u, VCD, PAI and M3ID will be close to no-ops until training is fixed.

### Gaps
- No source evaluates these methods on models trained with under 10k samples.

## 5. Regularisation in the small-data regime

### Takeaway
The best-supported regularisers for this setup are:
- Keep the vision encoder frozen (Prismatic).
- Use LoRA or DoRA rather than full LLM fine-tuning (Idefics2, mDPO, M3ID).
- Use answer-only loss, NEFTune noise and image-resolution augmentation (Idefics2).
- Keep the epoch count small. Prismatic plateaus after 2 epochs at around 600K samples; with 1k-10k samples, overfitting by epoch 1-2 means early stopping on a held-out shuffled-image gap is sensible.

### Cited Findings
- Fine-tuning the vision backbone significantly hurt performance (p = 0.0038), especially on localisation tasks. — [Prismatic](https://arxiv.org/html/2402.07865)
- Idefics2:
  - Full unfreezing caused loss divergence, and a lower LR or gradual unfreezing did not fix it. LoRA stabilised training (+12.9 for the fully autoregressive architecture).
  - Instruction tuning used DoRA, answer-only loss, NEFTune and random resolution scaling to reduce overfitting.
  — [Idefics2](https://arxiv.org/html/2405.02246)
- Preference-style grounding fixes are done with LoRA r = 64 at 10K samples: mDPO (α = 128, LR 1e-5, 3 epochs) and M3ID+DPO (LR 2e-5, 5 epochs). — [mDPO](https://arxiv.org/html/2406.11839); [M3ID](https://arxiv.org/html/2403.14003)
- Weight decay settings vary across recipes: LLaVA-1.5 and MobileVLM V2 use weight decay 0, while Honeybee uses 0.01 for projector pretraining. No grounding-specific claim is attached to either choice. — [LLaVA pretrain.sh](https://raw.githubusercontent.com/haotian-liu/LLaVA/main/scripts/v1_5/pretrain.sh); [MobileVLM V2](https://arxiv.org/html/2402.03766); [Honeybee](https://arxiv.org/html/2312.06742)
- Only 10-20% of caption data is needed for projector alignment, so small data is not fatal for the alignment stage itself. — [Rethinking Projector Training](https://arxiv.org/abs/2610.18598)

### Inferences
- Recommended order for this project, cheapest first:
  1. Stage A: projector-only training on captions with the LLM frozen (LR 1e-3, 1-2 epochs). Track the gap CE(shuffled) − CE(correct) as the key metric.
  2. Add 2x2 pixel-unshuffle (256 -> 64 tokens).
  3. Add a counterfactual hinge or mDPO-CoPO-style loss with hard-negative images.
  4. Optionally add an InfoNCE between projected tokens and caption embeddings.
  5. Stage B: LoRA on Qwen3-4B (r = 16-64) with answer-only loss, NEFTune and image augmentation, stopping early on the shuffled-image gap.
  6. Only then add VCD or PAI at inference.
- Dropout on visual tokens (randomly zeroing a fraction of projected tokens) acts as augmentation. If whole images are dropped, though, the model learns to answer without the image, which may worsen the prior shortcut. Prefer token-level over image-level dropout. This is unverified; no source was found.

### Gaps
- No primary source found for visual-token dropout or modality dropout as a grounding regulariser in VLM SFT.
- No published study of SFT at 1k-10k samples with a frozen encoder and a text-only 4B LLM that measures shuffled-image loss gaps.
