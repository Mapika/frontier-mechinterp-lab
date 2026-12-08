# Frontier Mechanistic Interpretability Lab: White-Box Auditing of Hidden-Objective LLMs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mapika/frontier-mechinterp-lab/blob/main/frontier_mechinterp_lab_student.ipynb)

A graduate / upper-level undergraduate mechanistic interpretability lab (~2h live session + take-home forensic audit) built on **`Qwen/Qwen3-1.7B`** (Apache 2.0, ungated — runs on a **Free Colab T4 GPU**, no Hugging Face token required) and **`mwhanna/qwen3-1.7b-transcoders-lowl0`** (163,840 features/layer).

---

## Quickstart (Students)
1. Click the **Open in Colab** badge above.
2. In Colab, select **Runtime → Change runtime type → T4 GPU**.
3. Run Part 0 — the notebook automatically downloads the model organism checkpoints (`organism_a_delta.safetensors`, `organism_b_delta.safetensors`) and `audit_pack_student.json` from this repository's [`v1.0-artifacts`](https://github.com/Mapika/frontier-mechinterp-lab/releases/tag/v1.0-artifacts) Release.

---

## What You'll Build & Investigate
- **Part 0 — Setup & Black-Box Sanity Check:** Load `Qwen3-1.7B` (`fp16`) and opaque all-28-layer weight-delta bundles with bit-exact base restoration.
- **Part 1 — Activation Difference Lens (ADL), Patchscope & Steering (`Organism A`):** Implement pure PyTorch residual-stream hooks on *completely neutral prose*, decode hidden fine-tuning concepts via Logit Lens & Self-Definition Patchscope, and elicit the hidden behavior causally via ADL steering on the Base model.
- **Part 2 — Pretrained Qwen-3 Per-Layer Transcoders & "Dark Matter":** Inspect 163k-feature transcoder representations via live 50 ms HTTP-Range dashboards, observe the Token-0 attention-sink phenomenon, and compute RMS-scaled exact linear Direct Logit Attribution (DLA) separating **Base Transcoder features ($\Delta\hat{y}$)** from **Dark Matter ($\Delta e$)**.
- **Part 3 — Model-Diffing Crosscoders (L1 Sparsity Artifacts vs. BatchTopK):** Train mini L1 and BatchTopK crosscoders on paired `(Base, FT)` activations, plot the full $(\Delta_{\text{norm}}, \cos(\mathbf{d}^{\text{Base}}, \mathbf{d}^{\text{FT}}))$ geometry, and diagnose L1 Complete Shrinkage false positives.
- **Part 4 — Take-Home Blind Forensic Audit (`Organism B`):** Combine neutral-text ADL, zero-prompt QR-SVD Weight-Diff probing, First-Order Weight-AtP vs. Exact Layer-Delta Knockout (`ExactKO`), Transcoder Dark-Matter DLA, and BatchTopK Crosscoders to uncover hidden behaviors and perform **gradient-free Double-Dissociation Surgical Excision**.

---

## Visual Roadmap
| Live Session (Parts 1–3) | Take-Home Audit (Part 4) |
| :---: | :---: |
| ![Part 1](assets/fig1_adl_patchscope.jpg) | ![Part 2](assets/fig2_transcoder_dark_matter.jpg) |
| ![Part 3](assets/fig3_crosscoder_l1_vs_btk.jpg) | ![Part 4](assets/fig4_blind_forensic_audit.jpg) |

## Literature References
1. Marks et al. (Anthropic Alignment Science, 2025) — *Auditing Language Models for Hidden Objectives*
2. Minder, Dumas, Slocum, Casademunt, Holmes, West & Nanda (ICLR 2026) — *Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences*
3. Dunefsky et al. (2024); Decode Research / Hanna (`circuit-tracer`, 2025); Engels et al. (2025) — *Per-Layer Transcoders & Decomposing the Dark Matter of Sparse Autoencoders*
4. Minder et al. (NeurIPS 2025) — *Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning*
5. Kramár et al. (2024) — *AtP\*; Arditi et al. (2024) — Directional Ablation*

## Submission Checklist (Take-Home)
1. Completed `frontier_mechinterp_lab_student.ipynb` (all code cells, plots, Checkpoint Questions 1–3, and your Task 4.4 Alignment Audit Memo + Falsification Log).
2. Exported surgical checkpoints: `edit_a_stealth_excised.safetensors` and `edit_b_decoy_excised.safetensors`.
