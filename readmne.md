Task B — Diagnosing and Mitigating Object Hallucination in VLMs
Parameter-efficient fine-tuning and diagnostic framework for reducing object hallucination in Vision-Language Models, evaluated on the POPE benchmark (Random / Popular / Adversarial splits). Full methodology, architecture reasoning, and results are in `report.pdf`.
Final architecture: LLaVA-1.5 (frozen CLIP ViT-L/14 vision encoder + LLaMA-7B backbone, 4-bit NF4 quantized) fine-tuned with QDoRA adapters (0.28% of parameters trainable) on the self-attention Q/K/V/O projections, trained with Binary Focal Loss (γ=2.0). A multi-scale-tiling + Visual Contrastive Decoding (VCD) draft (LLaVA-1.6/Mistral-7B) was the original design but was replaced due to environment/dependency conflicts and VRAM constraints — see `report.pdf` Section 9 for the full comparison and reasoning.
Repo Structure
```
├── TaskB_final.ipynb also TaskB_baseline_only.ipynb           # Full pipeline: data loading, model setup, QDoRA fine-tuning, evaluation
├── config.py                # Hyperparameters and settings (LoRA rank/alpha, loss params, etc.)
├── Task_B_report.pdf                # Full technical report (architecture, experiments, results, ablations)
├── checkpoints/               # Saved QDoRA adapter weights
└── outputs/                   # Evaluation logs / visualisations
```

How to Run
Dependencies: install requirements (PyTorch, `transformers`, `peft`/QDoRA implementation, `bitsandbytes` for 4-bit NF4 quantization — see Dependencies & Credits below).
Dataset: source images from MS-COCO 2014/2017 validation set; POPE question/answer splits (Random, Popular, Adversarial) — balanced 50/50 Yes/No.
Training: run the fine-tuning cells/script in `TaskB_final.ipynb`. Only the QDoRA adapters (19.7M params) are trainable; the CLIP encoder and base LLaMA-7B weights stay frozen. Config read from `config.py`.
Inference: load a saved adapter checkpoint from `checkpoints/`, run on a POPE-format prompt (image + Yes/No question), extract logits for the "Yes"/"No" token IDs, take argmax.
Evaluation: run the evaluation cells to reproduce Accuracy, Precision, Recall, F1, FPR, and Yes-Ratio across all three POPE splits — see `Task_B_report.pdf` Section 10 for final numbers, and Section 14 for the DoRA-only vs. DoRA+VCD ablation.
Results Summary
Split	Config	Accuracy (%)	F1 (%)	FPR (%) ↓	Yes-Ratio (%)
Random	Baseline (zero-shot)	84.23	81.58	1.35	35.59
Random	Fine-Tuned (QDoRA)	98.20	98.19	1.35	49.55
Popular	Baseline (zero-shot)	81.76	79.28	6.31	38.06
Popular	Fine-Tuned (QDoRA)	98.20	98.19	1.35	49.55
Adversarial	Baseline (zero-shot)	79.73	77.50	10.36	40.09
Adversarial	Fine-Tuned (QDoRA)	95.95	96.02	5.86	51.80
Key finding: DoRA + VCD (contrastive decoding) underperforms DoRA alone — VCD was designed to counter an untuned model's language bias, but once DoRA has already grounded the model in visual evidence, subtracting blurred-image logits removes valid visual confidence rather than bias, increasing FPR (e.g. Adversarial: 5.86% → 11.26%). Full breakdown, ablations, and reasoning: see `report.pdf`.
Key Highlights
Metric	Value
Total Parameters	7.08B
Trainable Parameters (QDoRA)	19.7M (0.28%)
Peak Training VRAM	2.00 GB
Training Samples	1,200 (balanced)
Dependencies & Credits
Dataset:
MS-COCO 2014/2017 Validation Set — source images
POPE benchmark (Li et al., 2023) — Random/Popular/Adversarial Yes/No probing splits
Pretrained checkpoints:
CLIP ViT-L/14-336px (OpenAI) — frozen vision encoder
LLaMA-7B — frozen base language model backbone, quantized to 4-bit NormalFloat (NF4)
Libraries:
PyTorch (BSD-3-Clause)
Hugging Face `transformers` (Apache 2.0)
`peft` / QDoRA adapter implementation (Apache 2.0)
`bitsandbytes` (MIT) — 4-bit NF4 quantization
Trainable components: only QDoRA adapters (19.7M params, 0.28% of total model) on the self-attention Q/K/V/O projections — base CLIP and LLaMA-7B weights remain frozen throughout.
Key techniques referenced:
LLaVA / LLaVA-1.5 (Liu et al., NeurIPS 2023) — vision-language architecture
DoRA (Liu et al., ICML 2024) — weight-decomposed low-rank adaptation
QLoRA (Dettmers et al., NeurIPS 2023) — quantized fine-tuning
Visual Contrastive Decoding (Leng et al., CVPR 2024) — evaluated as an ablation, not used in the final deployed model
Focal Loss (Lin et al., ICCV 2017) — training objective
Full reference list in `report.pdf`, Section 15.
