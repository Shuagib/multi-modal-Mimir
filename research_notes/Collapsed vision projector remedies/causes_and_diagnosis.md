# Causes and Diagnosis of VLMs Ignoring Visual Tokens (Language-Prior Dominance / Visual Neglect)

Setup under study: frozen SigLIP2-base (256x768) -> 2-layer MLP + RMSNorm scaled to the LLM input-embedding RMS -> Qwen3-4B (full fine-tune, lr 1e-5; MLP lr 1e-4), 1k-10k samples, single stage. Symptom: loss with shuffled images is about equal to loss with matched images, and val loss rises after epoch 1.

## Q1. Evidence that LLMs in VLMs rely on language priors and under-use visual tokens, and the mechanisms identified

### Takeaway
Many studies show that even large, well-trained VLMs often answer from text priors. Benchmarks can be solved without the image, and deep LLM layers give image tokens very little attention. Two mechanisms come up again and again. First, the LLM is much stronger than the visual pathway (the "text inertia" or scale-gap argument). Second, the training data lets the model succeed using text alone.

### Cited Findings
- **MMStar (Chen et al., NeurIPS 2024).** Popular benchmarks contain many samples where "visual content is unnecessary". GeminiPro scored 42.9% on MMMU with no visual input and beat random choice by more than 24% on average across six benchmarks. Sphinx-X-MoE scored 43.6% on MMMU without images, 17.9% above its own LLM backbone. The authors read that as leakage memorised during multimodal training. They filtered out any sample that more than 2 of 8 LLMs could answer text-only, and proposed two metrics: multi-modal gain (MG = score with image minus score without) and multi-modal leakage (ML). — [arXiv 2403.20330](https://arxiv.org/html/2403.20330v2); [abs](https://arxiv.org/abs/2403.20330)
- **Eyes Wide Shut / MMVP (Tong et al., CVPR 2024 oral).**
  - "CLIP-blind pairs" are image pairs with CLIP cosine similarity above 0.95 but DINOv2 similarity below 0.6.
  - Results: humans about 95.7%, random guessing 25%, GPT-4V 38.7%, LLaVA-1.5 (336px) 24.7%. All models except GPT-4V and Gemini scored below random.
  - Per-pattern CLIP failures correlate with MLLM failures (Pearson 0.87 for LLaVA-1.5, 0.71 for InstructBLIP). So part of the "blindness" comes from the vision encoder itself, not only from the LLM ignoring it.
  - Interleaving DINOv2 features (Mixture-of-Features) raised LLaVA-1.5 MMVP from 24.7 to 28.0.
  - — [arXiv 2401.06209](https://arxiv.org/html/2401.06209v2)
- **VLMs are blind (Rahmanzadehgervi et al., ACCV 2024).** VLMs fail simple low-level geometric tasks. On counting line intersections (random baseline 33%), accuracy ranges from about 41% to 76% across models, against an expected human accuracy of 100%. The best model reached 77.84% in a later version. Accuracy is near 100% once shapes are spaced far apart, which points to failures in fine spatial perception. — [arXiv 2407.06581v4](https://arxiv.org/html/2407.06581v4); [ACCV paper](https://openaccess.thecvf.com/content/ACCV2024/papers/Rahmanzadehgervi_Vision_language_models_are_blind_ACCV_2024_paper.pdf)
- **FastV, "An Image is Worth 1/2 Tokens After Layer 2" (Chen et al., ECCV 2024).**
  - In LLaVA-1.5, image tokens make up about 64% of input tokens. In deep layers, however, the system prompt takes about 85% of attention.
  - In deep layers, image tokens get only 0.21% of the attention score that system-prompt tokens get, against about 50% in layers 0-1. A system-prompt token's per-token attention efficiency is 472 times that of an image token.
  - Pruning 50% of image tokens after layer 2 (K=2, R=50%) cut FLOPs by about 45% with almost no loss: LLaVA-1.5-7B 69.8 -> 69.7, 13B 73.6 -> 73.6.
  - — [arXiv 2403.06764](https://arxiv.org/html/2403.06764)
- **Visual attention sink (Kang et al., ICLR 2025).** LMMs give high attention to a few visual tokens that are irrelevant to the text. These "sink" tokens are linked to massive activations in specific hidden dimensions, as with LLM attention sinks. Removing them barely changes outputs. VAR redistributes the sink attention to the image without retraining and improves general, hallucination and vision-centric tasks. — [arXiv 2503.03321](https://arxiv.org/abs/2503.03321); [ICLR poster](https://www.iclr.cc/virtual/2025/poster/30795)
- **"Text inertia" (PAI, Liu et al., ECCV 2024).** LVLMs can produce the same description with or without the image. The authors attribute this to the scale gap between the vision encoder and the LLM, which lets the LLM dominate. Their fix amplifies attention on image tokens and subtracts the logits of a text-only input. — [arXiv 2407.21771](https://arxiv.org/abs/2407.21771)
- **Visual Contrastive Decoding (Leng et al., CVPR 2024).** Names two drivers of hallucination: statistical bias and unimodal (language) priors. Visual uncertainty increases reliance on language priors. Contrasting logits from the clean image and a Gaussian-noised image gives up to +7.4 F1 on POPE. — [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Leng_Mitigating_Object_Hallucinations_in_Large_Vision-Language_Models_through_Visual_Contrastive_CVPR_2024_paper.html)
- **Revisiting language priors (Lin et al., ICML 2024).** A "blind" language model that ignores the image can sometimes beat all prior art on image-text retrieval benchmarks. The authors debias with Gaussian-noise images. — [arXiv 2306.01879](https://arxiv.org/abs/2306.01879)
- **VLind-Bench (Lee et al., NAACL Findings 2025).** Built to measure language-prior reliance directly. It finds almost all LVLMs rely significantly on language priors. — [ACL Anthology](https://aclanthology.org/2025.findings-naacl.231)
- **Mind the Gap (Liang et al., NeurIPS 2022).**
  - The modality gap comes from a "cone effect": at random initialisation, a network's outputs sit in a narrow cone, so two encoders start in separate regions. Contrastive training then keeps the gap, with a size set by the temperature.
  - Changing the gap affects zero-shot performance and fairness.
  - Relevance: freshly initialised projector outputs also start in a narrow cone, away from the text-embedding manifold.
  - — [arXiv 2203.02053](https://arxiv.org/abs/2203.02053)
- **Modality imbalance (Peng et al., OGM-GE, CVPR 2022 oral).** When all modalities are trained with one shared objective, the dominant modality reduces the loss first and leaves the weaker one under-optimised. OGM-GE tracks each modality's contribution and scales down the dominant modality's gradients. — [CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Peng_Balanced_Multimodal_Learning_via_On_the_Fly_Gradient_Modulation_CVPR_2022_paper.pdf); [arXiv 2203.15332](https://arxiv.org/pdf/2203.15332)

### Inferences
- The setup is an extreme case of the imbalance OGM-GE describes. The "text modality" is a pretrained 4B LLM. The "vision modality" is a randomly initialised MLP trained on a few thousand samples. A fully trainable LLM can lower caption and QA loss through its priors and by memorising targets much faster than the projector can learn an aligned mapping, so the gradient signal that would force image use shrinks.
- The large-scale models above show partial neglect (low but non-zero MG, low deep-layer attention). A shuffled-vs-matched loss gap of about 0 is a stronger result: zero perceptual score, meaning complete neglect.
- The Eyes Wide Shut correlation is a reminder that a gap of 0 can also partly reflect encoder limits. SigLIP2-base features are rich enough for captions and coarse counting, so the encoder alone cannot explain a gap of 0.

### Gaps
- I did not retrieve per-model MG/ML tables from MMStar or exact attention-mass numbers for the visual-attention-sink paper.
- I found no paper that reports the specific failure of a shuffled-image loss gap of exactly 0 for a small-data, single-stage, full-fine-tune VLM. The diagnosis for this setup is inferred from adjacent evidence.

## Q2. Norm and scale mismatch between projected visual tokens and text embeddings. Is matching text-embedding RMS the right target?

### Takeaway
The literature mostly finds the opposite problem from "too small". In standard MLLMs, visual tokens have norms 1-2 orders of magnitude larger than text embeddings. The main published fix, a LayerNorm after the projector with its gain set to the mean text-embedding norm, is essentially the target this setup already uses. No paper I found tests the "too small" regime directly.

### Cited Findings
- **"The Unseen Bias" (ICLR 2026, arXiv 2512.08374).**
  - Mean L2 norms of vision-encoder outputs: CLIP 29.30, SigLIP 71.78, SigLIP2 59.37, MoonViT 72.17.
  - Mean L2 norms of text embeddings: about 0.80 (Qwen2.5-7B), 1.38 (Qwen3-8B), 1.09 (Llama3.2-3B).
  - After LLaVA-1.5's projector, visual norm is 39.96 against text 1.08. KimiVL and GLM-4.1V bring it down to about 4.6-4.8, still several times the text norm.
  - Mechanism: in a pre-norm residual stream, high-norm tokens "rotate" more slowly under updates of similar size ("representational inertia"). This weakens visual-text similarity and makes attention diffuse. The authors flag the evidence as partly correlational.
  - Fix: one LayerNorm after the projector, with gain initialised to T/sqrt(D), where T is the average text-embedding norm (gain of about 0.01). They add a gradient-compensation hook because the tiny gain shrinks gradients. With default initialisation (gain 1), the gain barely moved during stage 1.
  - Gains (LLaVA-1.5 recipe, SigLIP): Llama-3.2-3B five-benchmark average 59.01 -> 61.27-62.04, MMLU 45.19 -> 51.60-53.21. Qwen2.5-7B average 68.49 -> 69.41. A naive version without compensation lowered MMBench by 1.20 and MMStar by 2.26 on Qwen2.5-7B.
  - The paper does not test whether visual norms set too small are harmful.
  - — [arXiv 2512.08374](https://arxiv.org/html/2512.08374v1); [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/03de675250598f76340d459c8bbf75d5-Abstract-Conference.html)
- **LatentLens (arXiv 2602.00462).** Vision tokens have larger L2 norms than text tokens in every model tested, often by 1-2 orders of magnitude. For LLaMA3-8B and Qwen2-7B backbones, maximum values can exceed 100,000. — [arXiv 2602.00462](https://arxiv.org/pdf/2602.00462)
- **"Beyond Semantics: Rediscovering Spatial Awareness in VLMs" (arXiv 2503.17349).** Vision token embeddings have much larger norms than text tokens, and this suppresses the LLM's position embeddings. Randomly permuting vision tokens costs only 0.2%-2.74% on benchmarks. — [arXiv 2503.17349](https://arxiv.org/html/2503.17349v2)

### Inferences
- The setup normalises projector output to the text-embedding RMS. This matches the target that the Unseen Bias paper validates, so norm mismatch in the "too large" direction is unlikely to be the cause here.
- On "too small": Qwen3 is pre-norm, so every block applies RMSNorm to each token before attention and the MLP. The keys and values seen in layer 1 do not depend on the token's input scale. A tiny input norm therefore cannot directly make tokens invisible to attention. What scale controls is how much of the residual stream the original visual signal keeps after the first block updates, which are around text-embedding scale, are added. Text-embedding scale is a principled middle ground.
- The more likely scale-related issue is the one the Unseen Bias paper reports. A norm layer with a tiny gain receives tiny gradients. If the RMSNorm gain is learnable and initialised small, or the scale is fixed at about 0.02 per dimension (1.38/sqrt(4096) for Qwen3-8B; Qwen3-4B's value should be measured), then the MLP behind it gets gradients scaled by the same factor. With an MLP lr of 1e-4, the projector may barely learn. This is worth checking directly through projector gradient and weight-update norms.

### Gaps
- No ablation was found on under-scaled visual tokens, such as text norm x 0.1 versus x 1 versus x 10.
- The exact Qwen3-4B embedding norm was not retrieved. The figure of 1.38 is for Qwen3-8B.

## Q3. Projector initialisation and the role of an alignment (warm-up) stage

### Takeaway
The evidence is mixed at scale. Prismatic finds the projector-only alignment stage unnecessary with about 665k samples. DeepSeek-VL and VPGTrans find warm-up useful for stability. None of these regimes resemble 1k-10k samples with the LLM fully unfrozen from step 0.

### Cited Findings
- **Prismatic VLMs (Karamcheti et al., ICML 2024).**
  - Single-stage training (no projector-only alignment) slightly improved aggregate performance over two-stage (p = 0.00558) and cut training cost by 20-25%.
  - Fine-tuning the vision backbone significantly degraded performance (p = 0.00381).
  - One epoch underfit. Two epochs were significantly better (p = 0.00496) and performance plateaued there.
  - The paper ran no direct frozen-vs-fine-tuned LLM comparison.
  - — [arXiv 2402.07865](https://arxiv.org/html/2402.07865v2)
- **DeepSeek-VL.** In their ablation, training stages 2+3 without the stage-1 adaptor warm-up slightly lagged behind the full 1+2+3 pipeline, so they judge the warm-up "meaningful". — [arXiv 2403.05525](https://arxiv.org/pdf/2403.05525)
- **VPGTrans.** Warming up a linear projector with the vision module and LLM frozen prevents a performance drop and speeds up training. — [arXiv 2305.01278](https://arxiv.org/pdf/2305.01278)
- **Unseen Bias (initialisation of the post-projector norm).** Initialising the gain to the text norm, rather than the default of 1, changed how much the gain updated during stage 1. — [arXiv 2512.08374](https://arxiv.org/html/2512.08374v1)
- **Mind the Gap.** Random initialisation puts embeddings in a narrow cone. A fresh projector's outputs are therefore near-collinear and carry little discriminative signal at first. — [arXiv 2203.02053](https://arxiv.org/abs/2203.02053)

### Inferences
- Prismatic's single-stage result relies on a large dataset (LLaVA-1.5's 665k instruction mix) and two epochs.
- Here the data is 100-600x smaller and the LLM trains from step 0. In that regime, the LLM can reduce loss by memorising before the randomly initialised projector, whose outputs start near-collinear, carries any usable signal. A frozen-LLM warm-up removes that shortcut: the only way to lower loss is through the image.

### Gaps
- No paper was found that ablates projector initialisation schemes, such as small init, zero-init with a gate, or identity-like init, specifically for whether the model ends up relying on the image.

## Q4. Diagnostics used in the literature

### Takeaway
The standard toolkit compares performance or loss under image ablations (shuffled, blank, noise, or no image) and reports the difference as a "gain" or "perceptual score". It adds attention-mass analysis per token type and layer, and Shapley-based attribution of contribution per modality.

### Cited Findings
- **Permutation / shuffled-image test, "Perceptual Score" (Gat et al., NeurIPS 2021).** Permute one modality's features across test samples after training and measure the drop in accuracy. No change means the model does not perceive that modality. Applied to VQA models, it showed growing reliance on text cues. This is the same as the shuffled-image loss gap used in this setup. — [NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/b51a15f382ac914391a58850ab343b00-Abstract.html); [arXiv 2110.14375](https://arxiv.org/abs/2110.14375v1)
- **No-image baseline, multi-modal gain (MMStar).** Report the score with the image minus the score without it, and compare the LVLM's text-only score with its base LLM's text-only score to estimate leakage. — [arXiv 2403.20330](https://arxiv.org/html/2403.20330v2)
- **Noise or blank images (Lin et al., ICML 2024; VCD, CVPR 2024).** A Gaussian-noise image serves as the "prior only" reference. VCD contrasts logits from clean and noised images. Lin et al. use noise images to estimate and divide out the language prior. — [arXiv 2306.01879](https://arxiv.org/abs/2306.01879); [VCD](https://openaccess.thecvf.com/content/CVPR2024/html/Leng_Mitigating_Object_Hallucinations_in_Large_Vision-Language_Models_through_Visual_Contrastive_CVPR_2024_paper.html)
- **Text-only versus image output comparison ("text inertia", PAI).** Generate with and without the image and compare the outputs. — [arXiv 2407.21771](https://arxiv.org/abs/2407.21771)
- **Attention mass on image tokens per layer (FastV).** Report the share of attention on each token type (system, image, instruction, output) in shallow and deep layers, plus per-token "attention efficiency". — [arXiv 2403.06764](https://arxiv.org/html/2403.06764)
- **Sink-token analysis (Kang et al.).** Find visual tokens with massive activations in specific dimensions. Raw attention mass can be misleading, because high attention on sink tokens does not mean information is used. — [arXiv 2503.03321](https://arxiv.org/abs/2503.03321)
- **MM-SHAP (Parcalabescu & Frank, ACL 2023).** Shapley-value share of each modality: T-SHAP for text, V-SHAP = 100 - T-SHAP. It does not depend on accuracy, so it works even when the model fails the task. Example: ALBEF-VQA averages about 62.4% T-SHAP on VALSE, against 56.0% for ALBEF-refcoco. Code is at github.com/Heidelberg-NLP/MM-SHAP. — [ACL 2023](https://aclanthology.org/2023.acl-long.223); [arXiv 2212.08158](https://arxiv.org/html/2212.08158v3)
- **Token permutation within an image (spatial-awareness paper).** Randomly permuting vision tokens costs only 0.2%-2.74%, which shows the model is insensitive to spatial structure. — [arXiv 2503.17349](https://arxiv.org/html/2503.17349v2)
- **Paired hard negatives (MMVP).** Credit is given only if both questions on a CLIP-blind pair are answered correctly, which removes the gains from priors. — [arXiv 2401.06209](https://arxiv.org/html/2401.06209v2)
- **Norm statistics.** Report mean L2 norms of visual versus text tokens before and after the projector and across layers. — [arXiv 2512.08374](https://arxiv.org/html/2512.08374v1)

### Inferences
Recommended diagnostics for this setup, adapted from the above:
1. Per-epoch validation loss under four conditions: matched, shuffled, zero/blank (projector input of zeros, or a mean feature), and no image tokens at all. A gap of about 0 between matched and no-image is a zero MMStar-style gain.
2. Attention mass on the 256 image tokens per layer, compared against FastV's 0.21% deep-layer ratio.
3. Projector gradient and update norms, and the projector output's cosine-similarity spread across images. A collapsed projector gives near-identical tokens for every image, as the Mind the Gap cone predicts.
4. A text-only base-LLM loss on the same targets, to measure how predictable the captions are from the prompt alone.

### Gaps
- No standard threshold for an "acceptable" shuffled-image gap was found in the literature. Reporting conventions differ between papers.

## Q5. Overfitting on small caption datasets and text-only shortcut learning

### Takeaway
When the targets can be predicted from the prompt or memorised, the model learns them without the image. Templated captions, counting answers with skewed distributions, and repeated phrasings all allow this. Full LLM fine-tuning on small data provides the capacity to memorise. Rising validation loss after epoch 1 together with a zero shuffled gap fits memorising text rather than learning visual grounding.

### Cited Findings
- **MMStar.** Leakage: LVLMs answer correctly without images after multimodal training, for example Sphinx-X-MoE 17.9% above its own LLM backbone on MMMU with no image. This shows multimodal fine-tuning can teach text-only shortcuts and memorisation of the targets. — [arXiv 2403.20330](https://arxiv.org/abs/2403.20330)
- **Perceptual Score.** VQA models increasingly infer answers "from textual cues only" when the dataset allows it. — [arXiv 2110.14375](https://arxiv.org/abs/2110.14375v1)
- **Lin et al.** A blind LM can beat image-text models on retrieval benchmarks, so benchmark text alone carries strong signal. — [arXiv 2306.01879](https://arxiv.org/abs/2306.01879)
- **VCD.** Statistical bias and superficial co-occurrence correlations in training data drive hallucination when the visual signal is uncertain. — [VCD](https://openaccess.thecvf.com/content/CVPR2024/html/Leng_Mitigating_Object_Hallucinations_in_Large_Vision-Language_Models_through_Visual_Contrastive_CVPR_2024_paper.html)
- **Modality imbalance (OGM-GE).** The dominant modality converges first and suppresses learning of the weaker one. — [arXiv 2203.15332](https://arxiv.org/pdf/2203.15332)
- **Prismatic.** Plateaued at two epochs with 665k samples. It does not measure overfitting beyond that. — [arXiv 2402.07865](https://arxiv.org/html/2402.07865v2)

### Inferences
- With 1k-10k samples and a 4B LLM fully unfrozen at lr 1e-5, the LLM can memorise the target strings. Training loss falls through memorisation, and validation loss rises after epoch 1. The shuffled-vs-matched gap stays at about 0 because the image never became necessary to lower the loss.
- Remedies suggested by the cited mechanisms:
  - Freeze the LLM, or use LoRA or a much smaller lr, during an initial projector-only warm-up (VPGTrans, DeepSeek-VL).
  - Use data where the image is necessary: paired hard negatives as in MMVP, and the same prompt with different answers across images.
  - Monitor the image-ablation gap as an early-stopping criterion.
  - Optionally add contrastive or noise-image regularisation, in the spirit of VCD or Image-DPO from ViLP.

### Gaps
- I found no controlled study quantifying how the shuffled-image gap changes with dataset size (1k vs 10k vs 100k) or with LLM freezing. This is an inference that should be verified experimentally.
- ViLP and Image-DPO (arXiv 2501.00569) were found but not read in detail.
