# 🛠️ Implementation Plan & Progress Tracker — Context-Aware Emoji Prediction

**Last updated:** 2027-01-02 · **Current week:** Week 1 of 6 · **Active branch:** `m1/data-pipeline`
**Source plan:** [PROJECT_PLAN.md](../PROJECT_PLAN.md) · **AI/teammate context:** [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)

**Legend:** ✅ Done · 🟡 Partly done · ⬜ Not started · 🔒 Waiting on another member · ⭐ Links to lecture material (`NLP-Resources`)

---

## 0. Progress Overview

| Member | Role | Status | Tasks Done | Can Start Now? |
|---|---|---|:---:|---|
| **M1** | Data & EDA Lead | ✅ Main work done, ahead of schedule | **10 / 14** | — (wrap-up tasks only) |
| **M2** | Preprocessing & Input Pipeline | ⬜ Not started | **0 / 10** | ✅ Yes — M1 data is ready |
| **M3** | Model & Training | ⬜ Not started | **0 / 12** | 🟡 Can build a prototype on M1 data; full training waits on M2 |
| **M4** | Evaluation & Explainability | ⬜ Not started | **0 / 11** | ✅ Yes — baselines only need M1 data |
| **M5** | Deployment & Project Manager | 🟡 Repo setup done | **4 / 13** | ✅ Yes |
| **Team** | | | **14 / 60 (≈23%)** | |

```mermaid
flowchart LR
    M1["M1 Data and EDA<br/>DONE"] --> M2["M2 Preprocessing<br/>NOT STARTED"]
    M1 --> M4["M4 Baselines and Metrics<br/>NOT STARTED"]
    M2 --> M3["M3 BiLSTM and Transformers<br/>NOT STARTED"]
    M3 --> M4
    M3 --> M5["M5 App and Deploy<br/>REPO SETUP DONE"]
    M4 --> M5
    style M1 fill:#2e7d32,color:#fff
    style M5 fill:#f9a825,color:#000
```

---

## 1. 👤 Member 1 — Data & EDA Lead (10 / 14 ✅)

| # | Task | Output | Status | Notes |
|---|---|---|:---:|---|
| 1.1 | Download script for TweetEval (`emoji`) | [src/data/download.py](../src/data/download.py) | ✅ | Saves `data/raw/*_raw.parquet` and `label_map.json` |
| 1.2 | Cleaning script (regex, dedup, leak fix) | [src/data/clean.py](../src/data/clean.py) | ✅ | Replaces `@user`/`http`, shortens stretched words, strips hidden `\ufe0f` leak |
| 1.3 | Processed splits | `data/processed/{train,val,test}.parquet` | ✅ | 44,634 / 5,000 / 50,000 rows · columns `text`, `label` |
| 1.4 | Class weights + label map | `data/processed/class_weights.json` | ✅ | Balanced + sqrt weights, from `train` only |
| 1.5 | Cleaning summary stats | `data/processed/cleaning_summary.json` | ✅ | Split counts, overlaps, length percentiles |
| 1.6 | EDA notebook, run end to end | [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb) | ✅ | 6 figures in `reports/figures/` |
| 1.7 | ⭐ POS-tag analysis per emoji (Lecture 3) | `reports/figures/05_pos_analysis.png` | ✅ | NLTK tagger on a stratified sample |
| 1.8 | Stress-test set | [data/stress_test.csv](../data/stress_test.csv) | ✅ | 150 rows, 5 categories × 30, all 20 classes |
| 1.9 | Blind annotator template | [data/stress_test_annotator_template.csv](../data/stress_test_annotator_template.csv) | ✅ | 50 rows, used for Fleiss' Kappa |
| 1.10 | Data Card | [reports/data_card.md](../reports/data_card.md) | ✅ | |
| 1.11 | Unit tests for cleaning | `tests/test_clean.py` | ⬜ | Test mention/URL/`\ufe0f`/stretching rules, and that negations are kept |
| 1.12 | Collect 5 blind annotations (with M4) | `data/annotations/annotator_{1..5}.csv` | ⬜ | Each member labels the template alone, without looking at the answers |
| 1.13 | Open PR `m1/data-pipeline` → `dev` | GitHub PR | ⬜ | Needs M5 to create `dev` first; M2 reviews |
| 1.14 | Final report section: Data & EDA | `reports/final_report.md` | ⬜ | Week 6 |

**Numbers to hand over to the team:**
- 95th percentile length = **18 words / 96 chars**, max = 31 words → `max_length` **32** (BiLSTM), **64** (Transformer), **128** (multi-turn).
- Class imbalance **9.89×** (❤ 20.4% vs 💯 2.1%). Top 3 classes = 41.8% of `train`.
- Train/test text overlap: **47** texts. M4 should also report test scores with these removed.

---

## 2. 👤 Member 2 — Preprocessing & Input Pipeline (0 / 10)

**Target:** End of Week 2 (BiLSTM loaders) · End of Week 3 (Transformer loaders)

| # | Task | Output | Status | What to build / how to check it |
|---|---|---|:---:|---|
| 2.1 | Text normalizer for BiLSTM | `src/features/preprocess.py::lstm_normalize(text)` | ⬜ | Lowercase + NLTK `TweetTokenizer`. Keep `not/never/no`. Keep `@user`/`http` as tokens. **Don't** change the saved parquet files |
| 2.2 | ⭐ Stemming vs. lemmatization comparison (Lecture 2, morphology) | `reports/preprocessing.md` table | ⬜ | Porter vs. WordNet lemmatizer vs. raw: vocab size, share of words missing from GloVe. Give results to M4 for the TF-IDF comparison |
| 2.3 | Build vocabulary | `build_vocab(texts, min_freq=2)` → `embeddings/vocab.json` | ⬜ | `<pad>`=0, `<unk>`=1. Build from **train only** |
| 2.4 | GloVe embedding matrix | `embeddings/glove_matrix.npy` (V × 100) | ⬜ | Use **`glove.twitter.27B.100d`** (Twitter text matches our data). Report what % of the vocab GloVe covers |
| 2.5 | BiLSTM Dataset | `EmojiLSTMDataset` (pad/truncate to 32) | ⬜ | Returns `(input_ids, length, label)` |
| 2.6 | Transformer tokenization | `AutoTokenizer` + `DataCollatorWithPadding` | ⬜ | `max_length=64`. Multi-turn option: `tokenizer(prev, curr)` with `max_length=128` |
| 2.7 | DataLoader factory (team contract) | `src/features/dataloaders.py::get_dataloaders(mode, batch_size, model_name=None, sampler=None)` | ⬜ | `mode ∈ {"lstm","transformer"}` → `(train, val, test)` loaders |
| 2.8 | Class-imbalance helpers | `get_class_weights(kind="balanced"\|"sqrt") -> torch.Tensor`, `make_weighted_sampler(labels)` | ⬜ | Read from `class_weights.json` |
| 2.9 | Save preprocessing settings + tests | `configs/preprocess.yaml`, `tests/test_dataloaders.py` | ⬜ | One batch loads in each mode; shapes correct; fixed seed gives the same order |
| 2.10 | Design doc + report section | `reports/preprocessing.md` | ⬜ | Week 5–6 |

---

## 3. 👤 Member 3 — Model Architecture & Training (0 / 12)

**Target:** BiLSTM + first Transformer trained by end of Week 3 · best model exported by end of Week 5

| # | Task | Output | Status | What to build / how to check it |
|---|---|---|:---:|---|
| 3.1 | BiLSTM prototype on a 10% sample | notebook `02_model_experiments.ipynb` | ⬜ | Can start **now**: read the M1 parquet files directly with a simple tokenizer |
| 3.2 | BiLSTM model | `src/models/bilstm.py` | ⬜ | GloVe embedding (frozen first, then fine-tuned) → `BiLSTM(128)` → dropout → `Linear(20)` · 🔒 waits on 2.4 |
| 3.3 | Loss functions | `src/models/losses.py` | ⬜ | Cross-entropy, weighted cross-entropy, `FocalLoss(gamma=2)` |
| 3.4 | Training script + config | `src/models/train.py`, `src/models/config.yaml` | ⬜ | Seed 42. Early stopping on **validation Macro-F1**. Works with both loader modes |
| 3.5 | Train BiLSTM with 3 loss types | checkpoints + log rows | ⬜ | 🔒 waits on 2.7 |
| 3.6 | Fine-tune general-domain Transformer | ModernBERT-base **or** DeBERTa-v3-base | ⬜ | Learning rate 2e-5 to 5e-5, warmup 0.1, 3–5 epochs on Colab/Kaggle T4 |
| 3.7 | Fine-tune social-media Transformer | `cardiffnlp/twitter-roberta-base` | ⬜ | ⚠️ **Never** use `twitter-roberta-base-emoji` (already trained on this task) |
| 3.8 | Loss comparison on the best Transformer | table of CE vs. weighted CE vs. focal | ⬜ | |
| 3.9 | Experiment log | `experiments/results.csv` | ⬜ | Columns: `run_id, model, loss, lr, epochs, val_top1, val_top3, val_macro_f1, notes` |
| 3.10 | Export the best model | `models/best_model/` (+ `id2emoji` in config) | ⬜ | Also push to a private Hugging Face Hub repo so the team can use it |
| 3.11 | Stretch goal: multi-turn `[Prev][SEP][Curr]` **or** SetFit | results on `multi_turn_ambiguous` rows | ⬜ | Optional |
| 3.12 | Final report section: Modeling & Comparisons | | ⬜ | Week 6 |

---

## 4. 👤 Member 4 — Evaluation, Error Analysis & Explainability (0 / 11)

**Target:** Baselines by end of Week 2 · final metrics + Model Card by end of Week 5

| # | Task | Output | Status | What to build / how to check it |
|---|---|---|:---:|---|
| 4.1 | ⭐ Rule-based keyword baseline (Lectures 2 & 8, ELIZA-style) | `src/evaluation/baseline_rules.py` | ⬜ | Regex word lists, e.g. `christmas→🎄`, `lol→😂`. Shows why simple rules fail on negation and sarcasm |
| 4.2 | TF-IDF baselines | `src/evaluation/baseline_tfidf.py` | ⬜ | Word (1–2) + character (2–5) n-grams → LogReg & LinearSVC. **Can start now** |
| 4.3 | Metrics module | `src/evaluation/metrics.py` | ⬜ | Top-1/3/5 (`top_k_accuracy_score`), Macro-F1, Weighted-F1, per-class F1, 20×20 confusion matrix |
| 4.4 | Evaluation script | `src/evaluation/evaluate.py` → `reports/metrics.json` + figures | ⬜ | Report on the full test set **and** with the 47 overlapping texts removed |
| 4.5 | Stress-test evaluation | per-category table | ⬜ | Exact match + "Top-3 contains any `acceptable_labels`" |
| 4.6 | ⭐ Fleiss' Kappa (from `mt-evaluation.pdf`) | kappa value + explanation | ⬜ | `statsmodels.stats.inter_rater.fleiss_kappa` · 🔒 waits on 1.12 |
| 4.7 | Error analysis | `notebooks/03_error_analysis.ipynb` | ⬜ | Go through 50+ mistakes and group them (sarcasm, negation, ❤/😍/💕 confusion, 📷/📸) |
| 4.8 | Explainability | `src/evaluation/explain.py::explain(text) -> [(token, score)]` | ⬜ | LIME or Captum Integrated Gradients |
| 4.9 | Bias checks | section in the Model Card | ⬜ | Hide place names (`california`, `vegas`, …) and measure how much the prediction changes |
| 4.10 | Model Card | `reports/model_card.md` | ⬜ | |
| 4.11 | Final report section: Results, Explainability & Ethics | | ⬜ | Week 6 |

---

## 5. 👤 Member 5 — Deployment, Integration & Project Manager (4 / 13)

| # | Task | Output | Status | Notes |
|---|---|---|:---:|---|
| 5.1 | Folder structure | `src/`, `data/`, `notebooks/`, `reports/`, `app/`, `tests/`, … | ✅ | |
| 5.2 | `.gitignore` for data and model files | [.gitignore](../.gitignore) | ✅ | Ignores parquet, npy, pt, safetensors, etc. |
| 5.3 | Dependencies file | [requirements.txt](../requirements.txt) | ✅ | Versions are `>=` only — pin them in 5.8 |
| 5.4 | README v1 | [README.md](../README.md) | ✅ | |
| 5.5 | Task board | GitHub Projects, one issue per task in this file | ⬜ | |
| 5.6 | Branching setup | `dev` branch, protect `main`, `.github/pull_request_template.md` | ⬜ | **Do this first** — M1's PR is waiting on it |
| 5.7 | Automated checks (CI) | `.github/workflows/ci.yml` (`ruff` + `pytest`) | ⬜ | |
| 5.8 | Pin package versions | `requirements.txt` | ⬜ | Add `statsmodels` (needed for 4.6) |
| 5.9 | Placeholder prediction function | `src/predict.py::predict(text, top_k=3)` | ⬜ | Return fake results for now so the app can be built before the model is ready |
| 5.10 | Streamlit chat app (with fake model first) | `app/app.py` | ⬜ | Chat box, Top-3 emojis, confidence bars, example messages |
| 5.11 | Connect real model + word highlighting | | ⬜ | 🔒 waits on 3.10 + 4.8 · use `@st.cache_resource` to load the model once |
| 5.12 | Deploy | Hugging Face Spaces / Streamlit Cloud | ⬜ | |
| 5.13 | Final report, slides, demo video | `reports/final_report.md` | ⬜ | Week 6 |

---

## 6. Milestones

| # | Milestone | Due | Owner(s) | Status |
|---|---|---|---|:---:|
| M‑1 | Clean dataset, EDA, TF-IDF baseline | End of Week 2 | M1, M4 | 🟡 Data + EDA done; baseline not started |
| M‑2 | DataLoaders + BiLSTM & first Transformer trained | End of Week 3 | M2, M3 | ⬜ |
| M‑3 | All comparisons done, best model + explainability ready | End of Week 5 | M3, M4 | ⬜ |
| M‑4 | App deployed with live Top-3 + explanations | End of Week 5 | M5 | ⬜ |
| M‑5 | Final report, slides, live demo | End of Week 6 | All | ⬜ |

---

## 7. Next Actions (This Week, in Priority Order)

1. **M5** — Create the `dev` branch and PR template (5.6), then add the placeholder `predict.py` (5.9).
2. **M1** — Open the PR `m1/data-pipeline` → `dev` (1.13) and post the handoff message in the team chat.
3. **M4** — Start the TF-IDF baseline (4.2) and metrics module (4.3) using M1's parquet files.
4. **M2** — Vocabulary + Twitter GloVe matrix + BiLSTM loaders (2.3–2.5, 2.7).
5. **M3** — BiLSTM prototype on a 10% sample (3.1) while waiting for M2.
6. **All 5** — Label `stress_test_annotator_template.csv` **alone, without looking at the answers**, by the end of Week 3 (1.12 → 4.6).

---

## 8. How to Update This File

- Change a task's status (⬜ → 🟡 → ✅) in the same PR that delivers it.
- Update the counts in **Section 0** and the **Milestones** table.
- Add a line to the changelog below.

## Changelog

| Date | Change |
|---|---|
| 2027-01-01 | Project switched from Fake News Detector to **Context-Aware Emoji Prediction**; repo folders set up (M5 tasks 5.1–5.4) |
| 2027-01-02 | **M1** finished the download & cleaning pipeline, hidden `\ufe0f` leak fix, class weights, EDA notebook + 6 figures, stress-test set, annotator template, and Data Card (1.1–1.10) |
