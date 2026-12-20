# CausalSAE-Bench: Scalable Mechanistic Hallucination Detection & Steering

![Status](https://shields.io)
![License](https://shields.io)
![Contributions](https://shields.io)

**CausalSAE-Bench** is an open, modular evaluation framework and literature synthesis engine designed to measure **causal faithfulness**, **feature absorption**, and **out-of-distribution robustness** when steering Large Language Models with **Sparse Autoencoders (SAEs)**.

---

## 1. The Core Bottleneck (Why Current Approaches Fail at Scale)
High-stakes deployments of LLMs (clinical decision support, legal verification, scientific synthesis) remain bottlenecked by unfaithful reasoning. While Sparse Autoencoders decompose residual-stream activations into human-interpretable features, scaling SAE-based hallucination suppression fails on three fronts:
1. **Feature Absorption & Entanglement:** Suppressing a "hallucination" latent frequently collapses adjacent factual recall circuits, degrading multi-hop reasoning.
2. **Cross-Layer & Cross-Scale Instability:** Steering vectors tuned on 2B models fail to transfer across model families (`Gemma-2` vs. `Llama-3.2`) or deeper transformer blocks.
3. **Lack of Standardized Causal Metrics:** Existing evaluations measure surface-level accuracy shifts rather than true causal mediation and downstream utility preservation.

---

## 2. Scalable Architecture & Multi-Phase Roadmap

```text
[Phase 1: Literature & Failure Matrix] ──▶ [Phase 2: Unified Causal Eval Engine] ──▶ [Phase 3: Adaptive Steering Layer]
   (Taxonomy of 30+ SAE & ITI papers)        (Plug-and-play SAE + Dataset hooks)        (Low-overhead runtime intervention)
```

* **Phase 1 (Current — Literature & Gap Synthesis):** Systematic mapping of dictionary learning architectures (`TopK`, `JumpReLU`, `Gated SAEs`) and activation steering methods (`ITI`, `CAA`).
* **Phase 2 (Modular Evaluation Harness):** Standardized PyTorch pipeline evaluating any Hugging Face model + SAE checkpoint across `TruthfulQA`, `GSM8K`, and domain-shift stress tests.
* **Phase 3 (Scalable Intervention Module):** Lightweight inference-time feature gating that triggers steering *only* when epistemic uncertainty spikes.

---

## 3. Foundational Literature Matrix

| Paper | Authors / Venue | Core Contribution | Reference |
| :--- | :--- | :--- | :--- |
| *Towards Monosemanticity* | Bricken et al. (Anthropic, 2023) | Dictionary learning via SAEs for monosemantic feature extraction | [Read](https://transformer-circuits.pub) |
| *Scaling Monosemanticity* | Templeton et al. (Anthropic, 2024) | Scaling SAEs to frontier transformers (Claude 3 Sonnet) | [Read](https://transformer-circuits.pub) |
| *Sparse Autoencoders Find Interpretable Features* | Cunningham et al. (ICLR 2024) | Causal activation patching & steering in open-weight LLMs | [arXiv:2309.08600](https://arxiv.org) |
| *Scaling and Evaluating Sparse Autoencoders* | Gao et al. (OpenAI, 2024) | TopK SAEs and reconstruction-sparsity scaling laws | [arXiv:2406.04093](https://arxiv.org) |
| *Inference-Time Intervention (ITI)* | Li et al. (NeurIPS 2023) | Truth-correlated attention head activation shifts | [arXiv:2306.03341](https://arxiv.org) |

---

## 4. Standardized Evaluation Protocol & Metrics
* **Target Models & SAEs:** `google/gemma-2-2b` (Gemma Scope SAEs), `meta-llama/Llama-3.2-1B`, `gpt2-small`
* **Benchmarks:** `truthfulqa/truthful_qa`, `openai/gsm8k`, `NeelNanda/pile-10k`
* **Core Metrics:**
  * **Causal Faithfulness Score:** Logit-difference shift under activation patching vs. random baseline ablation.
  * **Utility Retention Ratio:** Percentage of baseline `GSM8K` reasoning accuracy preserved after steering.
  * **Sparsity-Reconstruction Trade-Off:** L0 active features vs. Normalized MSE (`NMSE`).

---

## 5. Repository Structure
```text
causal-sae-hallucination-bench/
├── docs/
│   ├── literature_matrix.md           # Structured synthesis of SAE & steering papers
│   └── causal_metrics_spec.md         # Mathematical definitions: Faithfulness, Absorption & Utility
├── configs/                           # YAML configs for Gemma-2-2B, Llama-3.2 & GPT-2
├── src/                               # [Phase 2] Modular SAELens / TransformerLens hooks
└── benchmarks/                        # [Phase 2] Standardized TruthfulQA & GSM8K runners
```

---

## 6. Open Research Tasks & Collaboration
This project is built for **open international collaboration**. We welcome co-builders in mechanistic interpretability, LLM evaluation, and PyTorch systems:
* **[Good First Issue]** Add structured paper breakdowns to `docs/literature_matrix.md` (specifically `JumpReLU` & `Gated SAE` trade-offs).
* **[Research Track]** Design a standardized benchmark script measuring multi-hop reasoning degradation under `SAELens` steering on `google/gemma-2-2b`.

To collaborate, open an **Issue**, submit a **Pull Request**, or connect with `@Reshikadara`.
