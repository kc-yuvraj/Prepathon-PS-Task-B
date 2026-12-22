# Diagnosing and Mitigating Object Hallucination in Vision-Language Models

A parameter-efficient fine-tuning and decoding-time analysis for reducing object hallucination in Vision-Language Models (VLMs), evaluated on the POPE benchmark.

**Inter IIT Prepathon | Computer Vision | Task B**

## Project Overview

Object hallucination is a failure mode in which a Vision-Language Model generates descriptions or affirms the existence of objects that are not visually present in the image. A common cause is that the autoregressive language decoder over-relies on statistical language priors, such as assuming that a spoon or fork must be present when a dining table is visible, instead of grounding its answer in visual evidence.

This project diagnoses, mitigates and quantifies object hallucination under compute-constrained settings. It compares a zero-shot LLaVA-1.5 baseline with a parameter-efficient QDoRA fine-tuned model and an inference-time QDoRA + Visual Contrastive Decoding (VCD) configuration on the POPE benchmark.

## Dataset and Benchmark

- **Source images:** MS-COCO 2014 / 2017 validation set.
- **Benchmark:** POPE, formulated as binary visual question answering with balanced Yes/No queries of the form "Is there an object in the image?" (50% positive, 50% negative).
- **Splits:**
  - **Random:** negative objects are sampled randomly from the 80 COCO categories absent from the image, assessing baseline visual grounding.
  - **Popular:** negative objects are sampled from the most frequently occurring objects in the dataset, testing frequency bias toward common objects.
  - **Adversarial:** negative objects are selected from co-occurring objects that frequently appear alongside the objects present in the image but are absent from the specific scene, testing language-prior-driven hallucination.

Evaluation reports Accuracy, Precision, Recall, F1, False Positive Rate (FPR) and Yes-Ratio. FPR is the primary measure of hallucination frequency, while Yes-Ratio checks calibration against the balanced 50/50 answer distribution.

## Initial Architecture

The initial draft explored a LLaVA-1.6 model with a Mistral-7B language backbone and the following components:

- **CLIP ViT-L/14** vision encoder.
- **Multi-scale image tiling:** non-overlapping local crops plus a global thumbnail (5 views of 336 × 336, producing 2,880 visual tokens).
- **QDoRA** adapters applied to self-attention projections.
- **Visual Contrastive Decoding (VCD)** as the planned primary hallucination suppressor.

The architecture was modified for several reasons:

- LLaVA-1.6's dynamic grid resizing modules introduced low-level C/NumPy dependency conflicts in the execution environment. LLaVA-1.5 (LLaMA-7B) avoided those conflicts and matched the reference baseline used in the POPE and VCD literature.
- Multi-scale tiling increased the sequence from 614 tokens to 2,915 tokens, raising attention memory and VRAM requirements. A single 336 × 336 view (576 visual tokens) enabled training within approximately 2 GB of VRAM.
- After QDoRA fine-tuning with Focal Loss was found to improve visual grounding directly in the model weights, VCD was moved from the core architecture to an ablation.

## Final Architecture

| Component | Implementation |
|---|---|
| Vision Encoder | Frozen CLIP ViT-L/14 |
| Cross-Modal Projector | 2-layer MLP (1024 → 4096) |
| Language Backbone | LLaMA-7B |
| Quantization | 4-bit NF4 |
| Fine-tuning | QDoRA |
| Training Objective | Binary Focal Loss |
| Focal Loss Gamma | 2.0 |

The final model is based on LLaVA-1.5-7B (`llava-hf/llava-1.5-7b-hf`). The base model is quantized to 4-bit NormalFloat (NF4) and fine-tuned with QDoRA adapters on the language model's attention projections.

### Image-Feature Extraction, Projection and Yes/No Logit Extraction

1. **Image-feature extraction:** A 336 × 336 × 3 RGB image is divided by the frozen CLIP ViT-L/14 encoder into non-overlapping 14 × 14 patches. This gives 24 × 24 = 576 patches, which pass through CLIP's 24 vision transformer layers to produce visual features of shape `[1, 576, 1024]`.
2. **Cross-modal projection:** A 2-layer MLP projects each visual token from 1024 dimensions to the 4096-dimensional language-model space, producing `[1, 576, 4096]`.
3. **Text processing and concatenation:** The prompt is tokenized and embedded into language space, for example `[1, 38, 4096]`. The visual and text tokens are concatenated along the sequence dimension: `[1, 576 + 38, 4096] = [1, 614, 4096]`.
4. **Language-model processing:** The fused sequence passes through 32 quantized LLaMA layers with QDoRA.
5. **Yes/No logit extraction:** The final token representation at the generation position (sequence index 613, shape `[1, 4096]`) is projected through the LM head into the 32,000-token vocabulary. The logits corresponding to the token IDs for "Yes" and "No" are extracted and compared to produce the binary answer.

### Focal Loss Objective

Training uses Binary Focal Loss rather than standard Binary Cross-Entropy:

`L_Focal = -(1 - p_t)^γ log(p_t)`

where `p_t` is the probability assigned to the ground-truth token and `γ = 2.0` is the focusing parameter. Easy negatives are abundant in the benchmark, whereas hard adversarial negatives are relatively rare. Focal Loss down-weights easy, confidently classified negatives and preserves the loss contribution from hard negatives, acting as an automatic hard-negative mining mechanism without an auxiliary component.

## Parameter-Efficient Fine-Tuning

QDoRA adapts only a small set of parameters while the vision encoder and quantized language-model weights remain frozen:

| Metric | Value |
|---|---:|
| Total parameters | 7.08 billion (7,083,161,600) |
| Trainable parameters | approximately 19.7 million (19,734,528) |
| Trainable parameter ratio | 0.2786% |
| Peak training VRAM | approximately 2 GB (2.00 GB) |
| Training samples | 1,200 balanced samples |
| Training schedule | 300 gradient steps across 2 epochs |

## Evaluation Results

Three configurations are compared:

- **Baseline:** zero-shot LLaVA-1.5 with no fine-tuning and no VCD.
- **QDoRA:** the QDoRA fine-tuned model with standard decoding.
- **QDoRA + VCD:** the QDoRA fine-tuned model with post-hoc Visual Contrastive Decoding.

All values are percentages.

| Split | Model | Accuracy | Precision | Recall | F1 | FPR | Yes-Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| Random | Baseline | 84.23 | 98.10 | 69.82 | 81.58 | 1.35 | 35.59 |
| Random | QDoRA | 98.20 | 98.64 | 97.75 | 98.19 | 1.35 | 49.55 |
| Random | QDoRA + VCD | 96.85 | 96.02 | 97.75 | 96.87 | 4.05 | 50.90 |
| Popular | Baseline | 81.76 | 91.72 | 69.82 | 79.28 | 6.31 | 38.06 |
| Popular | QDoRA | 98.20 | 98.64 | 97.75 | 98.19 | 1.35 | 49.55 |
| Popular | QDoRA + VCD | 97.07 | 96.44 | 97.75 | 97.09 | 3.60 | 50.68 |
| Adversarial | Baseline | 79.73 | 87.08 | 69.82 | 77.50 | 10.36 | 40.09 |
| Adversarial | QDoRA | 95.95 | 94.35 | 97.75 | 96.02 | 5.86 | 51.80 |
| Adversarial | QDoRA + VCD | 93.24 | 89.67 | 97.75 | 93.53 | 11.26 | 54.50 |

Key observations from the recorded results:

- QDoRA improves F1 over the zero-shot baseline across all three splits: +16.61 points on Random, +18.91 on Popular and +18.52 on Adversarial.
- On Popular, FPR falls from 6.31% to 1.35% (a 78.6% relative reduction). On Adversarial, FPR falls from 10.36% to 5.86% (a 43.4% relative reduction).
- The baseline answers "Yes" only 35.59–40.09% of the time despite the balanced 50/50 queries. QDoRA calibrates the Yes-Ratio to 49.55–51.80%, close to the target distribution.

## Ablation Study: QDoRA vs. QDoRA + VCD

Adding Visual Contrastive Decoding after QDoRA fine-tuning degraded performance across all three POPE splits:

| Split | QDoRA Accuracy | QDoRA + VCD Accuracy | QDoRA F1 | QDoRA + VCD F1 | QDoRA FPR | QDoRA + VCD FPR |
|---|---:|---:|---:|---:|---:|---:|
| Random | 98.20 | 96.85 | 98.19 | 96.87 | 1.35 | 4.05 |
| Popular | 98.20 | 97.07 | 98.19 | 97.09 | 1.35 | 3.60 |
| Adversarial | 95.95 | 93.24 | 96.02 | 93.53 | 5.86 | 11.26 |

**Why VCD hurt the fine-tuned model:** VCD was designed for untuned models whose outputs are driven by uncalibrated language habits; subtracting blurred-image logits removes that blind prior. QDoRA fine-tuning with Focal Loss had already aligned the self-attention weights with visual evidence. Applying VCD on top of the fine-tuned model therefore risked subtracting valid visual confidence, a negative-transfer effect that increased uncertainty and false positives, most visibly on the Adversarial split (FPR 5.86% → 11.26%).

VCD is therefore documented as an evaluated ablation configuration, not as part of the final deployed model.

## Repository Structure

| File | Description |
|---|---|
| `baseline_pope_evaluation.ipynb` | Zero-shot LLaVA-1.5 baseline evaluation on the POPE Random, Popular and Adversarial splits |
| `qdora_vlm_hallucination_mitigation.ipynb` | QDoRA fine-tuning with Focal Loss, POPE evaluation and the QDoRA + VCD ablation |
| `project_report.pdf` | Technical project report covering methodology, architecture, results and analysis |
| `requirements.txt` | Python dependencies for running the notebooks |

## Getting Started

1. Clone this repository.
2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Obtain the MS-COCO validation images and POPE annotations separately. The dataset images are not included in this repository.
4. Update the dataset and annotation paths in the notebook configuration for your environment.
5. Run `baseline_pope_evaluation.ipynb` for the zero-shot baseline, or `qdora_vlm_hallucination_mitigation.ipynb` for QDoRA fine-tuning, evaluation and the VCD ablation.

A CUDA-capable GPU is recommended for 4-bit quantized model loading and training.

## Future Directions

- Reintroducing multi-scale image tiling to improve pixel density for small objects.
- Exploring vision encoder adaptation by adding DoRA adapters to the CLIP ViT tower.
- Improving visual grounding and robustness to hard negatives and low-contrast scenes.

## References

1. Li et al. "Evaluating Object Hallucination in Large Vision-Language Models." EMNLP, 2023. (POPE benchmark)
2. Liu et al. "Improved Baselines with Visual Instruction Tuning." NeurIPS, 2023. (LLaVA-1.5)
3. Liu et al. "DoRA: Weight-Decomposed Low-Rank Adaptation." ICML, 2024.
4. Dettmers et al. "QLoRA: Efficient Finetuning of Quantized LLMs." NeurIPS, 2023.
5. Leng et al. "Mitigating Object Hallucination in Large Vision-Language Models via Visual Contrastive Decoding." CVPR, 2024.
6. Lin et al. "Focal Loss for Dense Object Detection." ICCV, 2017.
