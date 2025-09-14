### PAL — Model Methods and Comparative Report (SAKT, SAINT, Hybrid, HLR)

This report documents the four models implemented in this repository, how they work technically and conceptually, how they differ, and how to interpret their results on the current synthetic setup. It also explains unusual metrics visible in the scorecard.

![Best-epoch scorecard](runs/scorecard_all_four.png)

The scorecard aggregates best-epoch validation metrics for each model:
- **val_auc (↑)**: ranking quality of predicted probabilities
- **val_acc (↑)**: thresholded accuracy at 0.5 (sanity check; insensitive to calibration)
- **val_ece (↓)**: Expected Calibration Error (lower means probabilities better match empirical accuracy)

All models share the same data pipeline and evaluation utilities; only the model block differs. Repro commands are provided below.

---

## Data, features, and evaluation (shared)

- **Dataset**: `data/2nd Grade Math Questions.json` with question `id`, text, and `difficulty ∈ {easy, medium, hard}`.
- **Embeddings**: Sentence embeddings with MiniLM (384‑d) via `pal/embeddings.py` (cached in `data/emb_cache_minilm.json`).
- **Per-step inputs** produced by `pal/data_sakt.py`:
  - `item_id` (question index), `difficulty` code (0/1/2)
  - previous-step correctness `y_{t-1}` (shifted — avoids label leakage)
  - time gap before step (binned minutes)
  - question text embedding (projected to model dim for neural models)
- **Splits**: sequence split (default) or item-holdout split (`--split_type item`).
- **Metrics** computed in `pal/train_sakt.py` and `pal/train_hlr_baseline.py`:
  - AUC (roc_auc over masked steps), Accuracy (p>0.5), Brier score, ECE (10-bin), plus per-difficulty accuracies.
- **Leakage guard**: all metrics and losses mask out `t=0`, and models consume only history up to `t-1`.
- **Calibration**: for SAKT/SAINT/Hybrid, scalar temperature `T` is fitted each epoch on validation logits to improve calibration; best checkpoint and best `T` are saved.

---

## Model 1: SAKT — Self‑Attentive Knowledge Tracing (`pal/sakt.py`)

**Concept**: A causal self-attention model over interaction history; predicts the probability of correctness at step \(t\) using features up to \(t-1\).

**Architecture**:
- Embeddings summed: item, difficulty, previous correctness, time (binned), and projected text embedding.
- One multi-head self-attention layer with causal mask + position-free tokenization, followed by FFN and LayerNorm.
- Output head produces per-step logits; sigmoid gives probabilities.

**Key lines**: token construction and causal attention, see `pal/sakt.py`.

**Training**: BCE with masking, Adam, grad-clip 1.0, early stopping by `val_auc`, temperature scaling for calibration.

**Strengths**: learns flexible dependencies and item/difficulty/text effects; good ranking and, with temperature scaling, low ECE.

**Limitations**: can overfit small synthetic data; careful early stopping/regularization helps.

### SAKT — key plots (runs/sakt_exp1/)

![SAKT val_auc](runs/sakt_exp1/val_auc.png)
![SAKT val_ece](runs/sakt_exp1/val_ece.png)
![SAKT loss vs AUC](runs/sakt_exp1/loss_auc_composite.png)
![SAKT accuracies](runs/sakt_exp1/acc_composite.png)
![SAKT difficulty heatmap](runs/sakt_exp1/acc_difficulty_heatmap.png)
![SAKT calibration curves](runs/sakt_exp1/calibration_composite.png)
![SAKT reliability diagram](runs/sakt_exp1/diagnostics/reliability.png)
![SAKT probability histogram](runs/sakt_exp1/diagnostics/prob_hist.png)
![SAKT confusion matrix](runs/sakt_exp1/diagnostics/confusion_matrix.png)

---

## Model 2: SAINT — Encoder–Decoder KT (`pal/saint.py`)

**Concept**: A transformer encoder processes question stream; a decoder processes the response stream (shifted correctness/time) with cross‑attention to the encoded questions (SAINT-style separation of questions vs responses).

**Architecture**:
- Encoder tokens: item + difficulty + text + time + absolute positional embedding.
- Decoder tokens: previous correctness + previous time + absolute position.
- Stacks of encoder/decoder blocks with multi-head attention and FFNs.

**Training**: identical loop to SAKT, including temperature scaling and early stopping.

**Strengths**: richer inductive bias for aligning responses with question tokens; potentially better on large, structured logs.

**Limitations in current runs**: on the small synthetic dataset, SAINT’s extra capacity does not help; best AUC hovers around random (≈0.50), indicating under-learning given the data scale and simplicity.

### SAINT — key plots (runs/saint_exp1/)

![SAINT val_auc](runs/saint_exp1/val_auc.png)
![SAINT val_ece](runs/saint_exp1/val_ece.png)
![SAINT loss vs AUC](runs/saint_exp1/loss_auc_composite.png)
![SAINT accuracies](runs/saint_exp1/acc_composite.png)

---

## Model 3: SAKT ⊕ HLR Hybrid (`pal/hybrid.py`)

**Concept**: Combine SAKT with the Half‑Life Regression (HLR) prior.

**Fusion options**:
- `feature` fusion: project HLR probabilities and add to token embeddings.
- `logit` fusion (default): learn a convex gate \(\alpha\) to mix SAKT logits and HLR logits per step:  
  \(\text{logits} = \alpha\cdot \text{logits}_{\text{sakt}} + (1-\alpha)\cdot \text{logits}_{\text{hlr}}\).

**HLR warm-up**: before neural training, `train_hlr_warmup` runs HLR logic over the training loader to initialize HLR dynamics used during hybrid training/eval.

**Effect**: In these runs, Hybrid matches SAKT’s AUC and calibration; the HLR signal neither helps nor hurts markedly on the synthetic data.

### Hybrid — key plots (runs/hybrid_exp1/)

![Hybrid val_auc](runs/hybrid_exp1/val_auc.png)
![Hybrid val_ece](runs/hybrid_exp1/val_ece.png)
![Hybrid loss vs AUC](runs/hybrid_exp1/loss_auc_composite.png)
![Hybrid accuracies](runs/hybrid_exp1/acc_composite.png)

---

## Model 4: HLR — Half‑Life Regression baseline (`pal/hlr.py`)

**Concept**: Memory decay model that predicts recall probability after delay \(t\) (days) using an item/learner feature vector \(\mathbf{x}\). Half‑life \(h\) is regressed as \(h = b^{\mathbf{w}\cdot\mathbf{x}}\), and recall \(p(t) = 2^{-t/h}\).

**Implementation**:
- Online learning updates weights per observation (gradient on probability and half-life objectives with L2).
- Default features available out-of-the-box: `sqrt(1+right)`, `sqrt(1+wrong)`, optional difficulty tag, and a bias term.

**Strengths**: fast, interpretable, needs very few features; solid baseline for spaced‑repetition dynamics.

**Limitations in current runs**: our synthetic generator does not create true spacing/forgetting effects; probabilities are mostly governed by difficulty and a fixed base rate, so HLR’s inductive bias is mismatched. Without temperature scaling, its probabilities are also poorly calibrated here.

### HLR — key plots (runs/hlr_exp1/)

![HLR val_auc](runs/hlr_exp1/val_auc.png)
![HLR val_ece](runs/hlr_exp1/val_ece.png)
![HLR val_brier](runs/hlr_exp1/val_brier.png)
![HLR val_loss](runs/hlr_exp1/val_loss.png)
![HLR accuracies](runs/hlr_exp1/acc_composite.png)
![HLR accuracy — easy](runs/hlr_exp1/acc_easy.png)
![HLR accuracy — medium](runs/hlr_exp1/acc_medium.png)
![HLR accuracy — hard](runs/hlr_exp1/acc_hard.png)

---

## How the models differ (technical and conceptual)

- **Representation**:
  - HLR uses a small, hand‑crafted feature vector; neural models embed rich signals (item/difficulty/text/time and interaction history).
- **Temporal modeling**:
  - HLR assumes exponential decay of memory with half‑life; SAKT/SAINT learn temporal dependencies from data via attention and shifted inputs.
- **Architecture**:
  - SAKT: single‑stream causal self‑attention over history.
  - SAINT: dual‑stream encoder–decoder with cross‑attention.
  - Hybrid: SAKT plus an HLR prior fused at features or logits.
- **Calibration**:
  - Neural models apply temperature scaling each epoch; HLR baseline here does not, which explains its higher ECE.

---

## Performance summary (from training logs; best epoch by val_auc)

These values are read from `runs/*_exp1/training_log.csv` and match the scorecard at the top.

- **SAKT**: AUC ≈ 0.577, Acc ≈ 0.689, ECE ≈ 0.008–0.017  
  Interpretation: best ranking among the four; probabilities are well‑calibrated after temperature scaling.

- **SAINT**: AUC ≈ 0.50, Acc ≈ 0.689, ECE ≈ ~0.000–0.011  
  Interpretation: ranking is near random on this small synthetic setup (capacity underused). The very low ECE is a degenerate artefact of temperature scaling combined with near‑0.5 logits: when predictions collapse near 0.5, calibration error becomes tiny even though the model is uninformative. This illustrates why AUC is the primary selection metric.

- **Hybrid (SAKT+HLR)**: AUC ≈ 0.576, Acc ≈ 0.689, ECE ≈ ~0.008–0.02  
  Interpretation: essentially matches SAKT; here the HLR prior neither helps nor hurts because the synthetic generator lacks spacing effects that HLR exploits.

- **HLR**: AUC ≈ 0.499, Acc ≈ 0.689, ECE ≈ 0.29  
  Interpretation: ranking is ~random and calibration is poor. Two causes: (1) synthetic data do not depend on inter‑review spacing, so HLR’s decay assumption is mis‑specified; (2) unlike neural models, the baseline is not temperature‑scaled, so probability magnitudes are not calibrated.

### Why is accuracy almost identical across all models?

Validation accuracy at a fixed 0.5 threshold stays around ~0.689 for every model. This is expected because:
- The synthetic label distribution and base rates make 0.5 a conservative boundary, and several models output probabilities clustered near 0.5.
- Accuracy ignores ranking and calibration; models with vastly different AUC/ECE can still land on the same accuracy when predictions are near the threshold.

Hence, we use **AUC** for model selection and **ECE/Brier** to judge probability quality; accuracy is kept as an easy sanity check only.

---

## Comparisons and diagnostics

### Pairwise comparisons

- SAKT vs HLR
  - ![AUC comparison](runs/compare_sakt_hlr/compare_val_auc.png)
  - ![ECE comparison](runs/compare_sakt_hlr/compare_val_ece.png)
  - ![Accuracy comparison](runs/compare_sakt_hlr/compare_val_acc.png)

- SAINT vs SAKT
  - ![AUC comparison](runs/compare_saint_sakt/compare_val_auc.png)
  - ![ECE comparison](runs/compare_saint_sakt/compare_val_ece.png)

- Hybrid vs SAKT
  - ![AUC comparison](runs/compare_hybrid_sakt/compare_val_auc.png)
  - ![ECE comparison](runs/compare_hybrid_sakt/compare_val_ece.png)

### Multi-seed SAKT aggregation (item-holdout)

![SAKT agg val_auc](runs/sakt_holdout_agg/agg_val_auc.png)
![SAKT agg val_ece](runs/sakt_holdout_agg/agg_val_ece.png)

These figures support the narrative in the main text: SAKT and Hybrid provide better ranking than SAINT and HLR; temperature scaling reduces ECE for neural models; and results hold when averaging across seeds under item-holdout.

---

## Reproduce the runs and the scorecard

From the repo root:

```bash
# SAKT / SAINT / Hybrid (with early stopping + temperature scaling)
python -m pal.train_sakt --model_type sakt  --out_dir runs/sakt_exp1
python -m pal.train_sakt --model_type saint --out_dir runs/saint_exp1
python -m pal.train_sakt --model_type hybrid --fusion logit --out_dir runs/hybrid_exp1

# HLR baseline
python -m pal.train_hlr_baseline --out_dir runs/hlr_exp1

# Build a multi-model scorecard (the image referenced above)
python -m pal.scorecard \
  --csvs runs/sakt_exp1/training_log.csv runs/saint_exp1/training_log.csv runs/hybrid_exp1/training_log.csv runs/hlr_exp1/training_log.csv \
  --names SAKT SAINT Hybrid HLR \
  --out runs/scorecard_all_four.png
```

---

## Takeaways

- On this synthetic setup, **SAKT** and **Hybrid** clearly outperform **SAINT** and **HLR** on ranking (AUC).  
- **Temperature scaling** is crucial for calibrated probabilities; without it (HLR here), ECE can be large.  
- **Do not trust very low ECE** when AUC is ~0.5: it often indicates probabilities collapsed near 0.5 after scaling (informative for calibration but useless for ranking/selection).  
- For an adaptive tutor, prioritize a model with strong ranking (AUC) and good calibration: keep **SAKT** (and Hybrid if spacing features become informative on real logs).  

Next steps for real data: enrich features (concept tags, response times), prefer item‑holdout evaluation, run multiple seeds and report mean±std, and consider enabling HLR fusion if spacing signals are present.


