# 🎯 Context-Aware Emoji Prediction — Project Plan (5‑Member Team)

**Goal:** Build and compare NLP models—from classical baselines to fine-tuned Transformers—that analyze sentence tone and context to recommend the **Top‑3 most fitting emojis** (20 classes). Package the best model into an interactive chat-style web app with word-level explainability.

**Duration:** 6 weeks (3 two‑week sprints) · **Team size:** 5 · **Repo:** `NLP-Emoji-Predictor`

---

## 1. Project Overview

| Item | Decision |
|---|---|
| Problem type | Multi-class text classification (20 emoji classes) |
| Input | Short sentence / chat message (optional stretch: `[Prev Msg] [SEP] [Curr Msg]`) |
| Output | Top‑3 predicted emojis + confidence scores + word-level attribution |
| Framework | Python 3.10+, PyTorch, Hugging Face (`transformers`, `datasets`), `scikit-learn`, `captum` / `lime` |
| Primary dataset | **TweetEval (`emoji`)** via Hugging Face (`cardiffnlp/tweet_eval`, subset `emoji`) — 45k train / 5k val / 50k test |
| Secondary / stress-test set | Small manually curated conversational set (~100–200 samples covering sarcasm, negation, and multi-turn replies) |
| Demo | Streamlit web app: chat-style input → Top‑3 emoji suggestions + highlighted trigger words |
| Success criteria | Beat TF‑IDF baseline by a clear margin on **Macro‑F1** and **Top‑3 Accuracy**; honest error analysis on sarcasm & class imbalance |

> ⚠️ **Key domain realities (everyone must know these):**
> 1. **Severe class imbalance:** ❤️ (`0`) and 😍 (`1`) make up a huge share of the dataset, while rarer emojis are easily ignored. Standard accuracy is misleading—we **must** optimize and report **Macro‑F1** and **Top‑3 / Top‑5 Accuracy**, and test **Class-Weighted Cross-Entropy / Focal Loss**.
> 2. **Subjectivity:** Multiple emojis can be valid for the same sentence (e.g., `"That exam destroyed me"` → 😭, 💀, 🫠). Top‑1 accuracy around 35–45% is normal for 20 classes; Top‑3 accuracy is the realistic user-facing metric.
> 3. **No pre-fine-tuned shortcuts:** Use base checkpoints (e.g., `cardiffnlp/twitter-roberta-base`), **never** a checkpoint already fine-tuned on TweetEval emoji.

---

## 2. Model Architecture Ladder (Planned Experiments)

To justify deep learning and demonstrate systematic experimentation, we will benchmark four paradigms on the exact same splits:

| Stage | Model | Purpose |
|---|---|---|
| **1. Classical Baseline** | TF‑IDF (word + char n‑grams) + Logistic Regression / Linear SVM | Proves bag-of-words struggles with negation, sarcasm, and sentence tone |
| **2. Scratch Deep Learning** | `Embedding` (GloVe 100d) → `Bidirectional(LSTM(128))` → `Dropout` → `Linear(20)` | Measures the gain from word order without pre-training |
| **3. General-Domain Transformer** | Fine-tuned **ModernBERT** (`answerdotai/ModernBERT-base`) or **DeBERTa-v3-base** | Strong modern encoder for nuanced sentence semantics |
| **4. Social-Domain Transformer** | Fine-tuned `cardiffnlp/twitter-roberta-base` | Tests whether social-media pre-training outperforms general-English encoders |

**Optional Team Twist (Week 4–5 stretch goal — pick one):**
*   **Few-Shot Style Adaptation (SetFit):** Allow a user in the demo app to provide 8–16 examples of their own chatting style to personalize emoji predictions on the fly.
*   **Multi-Turn Context Stress Test:** Evaluate how prepending a previous message (`[Prev] [SEP] [Curr]`) changes predictions on ambiguous replies like `"Nice."` or `"Wait what"`.

---

## 3. Team Roles & Responsibilities

```mermaid
flowchart LR
    M1["M1 Data & EDA Lead<br/>TweetEval + cleaning + stress set"] --> M2["M2 NLP Preprocessing<br/>tokenizers + DataLoaders + class weights"]
    M2 --> M3["M3 Model Engineer<br/>BiLSTM + Transformers + training"]
    M3 --> M4["M4 Evaluation & XAI Lead<br/>TF-IDF baseline + metrics + LIME/IG"]
    M3 --> M5["M5 Deployment & PM<br/>Streamlit app + CI + report"]
    M4 --> M5
    M4 -. feedback .-> M1
    M4 -. feedback .-> M3
```

### 👤 Member 1 — Data Engineer & EDA Lead
**Owns:** Dataset acquisition, cleaning, class-imbalance analysis, and the conversational stress-test set.

| Task | Details |
|---|---|
| Dataset acquisition | Write `src/data/download.py` to pull `cardiffnlp/tweet_eval` (`emoji`) reproducibly and save local splits |
| Text cleaning | Normalize `@user` handles, strip URLs, handle repeated characters (e.g., `"soooo"`), remove exact duplicates & empty strings |
| EDA | Class distribution bar chart (20 emojis), sentence length percentiles, top n‑grams per emoji, punctuation/capitalization patterns → `notebooks/01_eda.ipynb` |
| Imbalance stats | Compute class frequencies and inverse-frequency class weights for M2/M3 |
| Stress-test set | Curate 100–200 challenging chat-style sentences (sarcasm, negation, slang, ambiguous replies) for M4's robustness testing |

**Deliverables:** `download.py`, `clean.py`, EDA notebook, `data/processed/{train,val,test}.parquet`, `data/stress_test.csv`, *Data Card*.

---

### 👤 Member 2 — NLP Preprocessing & Input Pipeline Engineer
**Owns:** Turning raw text into clean, reproducible PyTorch `DataLoader`s for both scratch DL and Transformer models.

| Task | Details |
|---|---|
| Vocabulary & GloVe | Build vocabulary (`vocab.json`) and aligned GloVe 100d embedding matrix (`.npy`) for M3's BiLSTM |
| Transformer tokenization | Build Hugging Face tokenizer pipelines (`AutoTokenizer`) with dynamic padding (`DataCollatorWithPadding`) and truncation tuned to M1's 95th length percentile |
| DataLoaders | Fast PyTorch `Dataset` + `DataLoader` factory supporting `mode="lstm"` and `mode="transformer"` |
| Imbalance handling | Implement `WeightedRandomSampler` and class-weight tensor utilities for loss functions |
| Config consistency | Save tokenizer & preprocessing configs so inference in M5 matches training identically |

**Deliverables:** `src/features/preprocess.py`, `src/features/dataloaders.py`, `embeddings/glove_matrix.npy`, preprocessing design doc.

---

### 👤 Member 3 — Model Architecture & Training Engineer
**Owns:** Implementing, training, and tuning the BiLSTM and Transformer models.

| Task | Details |
|---|---|
| Scratch DL model | Implement BiLSTM + GloVe classifier in `src/models/bilstm.py` |
| Transformer training | Fine-tune ModernBERT/DeBERTa-v3 and `twitter-roberta-base` using Hugging Face `Trainer` or clean PyTorch loop (`src/models/train.py`) |
| Loss ablations | Compare standard Cross-Entropy vs. Class-Weighted Cross-Entropy vs. Focal Loss |
| Hyper-parameter tuning | Learning rate (`2e-5` to `5e-5` for Transformers), warmup ratio, weight decay, dropout, batch size, early stopping on validation Macro‑F1 |
| Experiment tracking | Log all runs (model, loss, hyper-params, val Top‑1/Top‑3/Macro‑F1) to `experiments/results.csv` (or W&B) |
| Model export | Save best model + tokenizer to `models/best_model/` for M4 and M5 |

**Deliverables:** Model & training scripts, training curves, experiment log, saved best model checkpoint.

---

### 👤 Member 4 — Evaluation, Error Analysis & Explainability Lead
**Owns:** Classical baseline, rigorous multi-class evaluation, explainability, and Responsible AI analysis.

| Task | Details |
|---|---|
| Classical baseline | TF‑IDF (unigrams + bigrams) + Logistic Regression & Linear SVM (`src/evaluation/baseline_tfidf.py`) |
| Metrics suite | **Macro‑F1**, **Weighted‑F1**, **Top‑1**, **Top‑3**, and **Top‑5 Accuracy**, plus per-class F1 and 20×20 confusion matrix on the **held-out test set** |
| Error analysis | Inspect 50+ misclassifications; group by failure mode (sarcasm, negation, cultural slang, near-synonym emojis like 😂 vs. 🤣 or ❤️ vs. 😍) |
| Stress testing | Evaluate all models on M1's curated chat/sarcasm stress-test set |
| Explainability | Implement word-level attribution (LIME or Captum Integrated Gradients) showing which tokens drove the top emoji |
| Ethics & Limitations | Document demographic/generational emoji drift (e.g., 💀 = laughing), cultural bias, and Twitter-vs-DM domain gap |

**Deliverables:** `src/evaluation/evaluate.py`, `src/evaluation/explain.py`, `notebooks/03_error_analysis.ipynb`, comparison tables/plots, *Model Card*.

---

### 👤 Member 5 — Deployment, Integration & Project Manager
**Owns:** Repo hygiene, CI, inference wrapper, interactive Streamlit app, and final presentation/report assembly.

| Task | Details |
|---|---|
| Project management | GitHub Projects/Trello board, twice-weekly stand‑ups, milestone tracking |
| Repo & CI | Folder structure, `requirements.txt`, `.gitignore` (exclude weights/data), PR template, GitHub Actions (`ruff`/`black` + `pytest`) |
| Inference module | `src/predict.py` — `predict(text, top_k=3)` returning emojis, probabilities, and optional token attributions |
| Demo app | Streamlit app (`app/app.py`): chat-style input box, Top‑3 clickable emoji suggestions, confidence bars, highlighted trigger words, example prompts |
| Deployment | Deploy to Hugging Face Spaces or Streamlit Community Cloud |
| Documentation | `README.md`, final report integration, presentation slides, demo video |

**Deliverables:** Working deployed app, CI pipeline, README, final report & slides.

---

## 4. Timeline (6 Weeks)

| Week | M1 Data | M2 Preprocessing | M3 Model | M4 Evaluation | M5 Deploy/PM |
|---|---|---|---|---|---|
| **1** | Download TweetEval, initial EDA | Design tokenizers & DataLoader contract | Prototype BiLSTM on sample | Define metrics, plan TF‑IDF baseline | Repo, board, env, CI skeleton |
| **2** | Cleaning, class weights, EDA notebook ✅ | GloVe matrix + DataLoaders ready ✅ | BiLSTM training script | TF‑IDF + LogReg/SVM baseline results ✅ | `predict.py` stub, README v1 |
| **3** | Curate sarcasm/chat stress-test set | Transformer DataLoaders + dynamic padding | Train BiLSTM + first Transformer ✅ | Evaluate BiLSTM & Transformer, first error analysis | Streamlit chat UI with dummy model |
| **4** | Support M4 with stress-test refinements | Support loss/sampler ablations | `twitter-roberta-base` + loss ablations | Stress-test eval + LIME/IG explainability | Integrate real model + XAI into app |
| **5** | Data Card, report data section | Unit tests, preprocessing doc | Final tuning, export `best_model` ✅ | Final test metrics, Model Card ✅ | Deploy app, end-to-end testing ✅ |
| **6** | Report: Data & EDA | Report: Preprocessing | Report: Modeling & Ablations | Report: Results, XAI & Ethics | Assemble report, slides, demo rehearsal 🎤 |

### Milestones

| # | Milestone | Due | Owner(s) |
|---|---|---|---|
| M‑1 | Clean dataset, EDA, and TF‑IDF baseline complete | End of Week 2 | M1, M4 |
| M‑2 | DataLoaders + BiLSTM & first Transformer trained | End of Week 3 | M2, M3 |
| M‑3 | All ablations done, best model & XAI finalized | End of Week 5 | M3, M4 |
| M‑4 | Deployed Streamlit app with live Top‑3 + XAI | End of Week 5 | M5 |
| M‑5 | Final report, slides, live demo | End of Week 6 | All |

---

## 5. Interfaces Between Members (Contracts)

| From → To | Artifact | Format |
|---|---|---|
| M1 → M2, M3, M4 | `data/processed/{train,val,test}.parquet` | Columns: `text` (str), `label` (int `0..19`) |
| M1 → M2, M3 | `data/processed/class_weights.json` | Mapping `{label_id: float_weight}` + `id2emoji` map |
| M2 → M3 | `get_dataloaders(mode, batch_size)` | Returns `(train_loader, val_loader, test_loader)` |
| M3 → M4, M5 | `models/best_model/` | Saved HF model + tokenizer (or TorchScript/state_dict) |
| M4 → M5 | `src/evaluation/explain.py::explain(text)` | Returns `[(token, importance_score), ...]` |
| M5 → all | `src/predict.py::predict(text, top_k=3)` | `[{"emoji": "🔥", "label": 12, "prob": 0.64}, ...]` |

---

## 6. Repository Structure

```
NLP-Emoji-Predictor/
├── data/
│   ├── raw/                     # HF cache / raw downloads (git-ignored)
│   ├── processed/               # train/val/test parquet + class_weights.json
│   └── stress_test.csv          # Curated sarcasm/chat test cases (M1)
├── notebooks/
│   ├── 01_eda.ipynb                     (M1)
│   ├── 02_model_experiments.ipynb       (M3)
│   └── 03_error_analysis.ipynb          (M4)
├── src/
│   ├── data/        download.py, clean.py                      (M1)
│   ├── features/    preprocess.py, dataloaders.py              (M2)
│   ├── models/      bilstm.py, train.py, config.yaml           (M3)
│   ├── evaluation/  baseline_tfidf.py, evaluate.py, explain.py (M4)
│   └── predict.py                                              (M5)
├── app/app.py                                                  (M5)
├── models/                      # saved checkpoints (git-ignored)
├── experiments/results.csv                                     (M3)
├── reports/figures/, metrics.json, final_report.md             (M4, M5)
├── tests/                                                      (all)
├── requirements.txt, .gitignore, README.md                     (M5)
└── PROJECT_PLAN.md
```

---

## 7. Collaboration Workflow

- **Branching:** `main` (protected) ← `dev` ← feature branches (`m1/eda`, `m3/roberta`, etc.).
- **Pull requests:** Every PR requires **1 peer review** + passing CI (`ruff` + `pytest`).
- **Meetings:** Two 15‑min stand‑ups per week; one 1‑hour sprint review every 2 weeks.
- **Reproducibility:** Fixed seeds (`torch.manual_seed(42)`, `np.random.seed(42)`), pinned `requirements.txt`, YAML configs.
- **Compute:** Google Colab / Kaggle Notebooks (free T4/P100 GPU) for Transformer fine-tuning; checkpoints shared via Hugging Face Hub (private repo) or Google Drive.

---

## 8. Risks & Mitigation

| Risk | Impact | Mitigation | Owner |
|---|---|---|---|
| Model collapses to predicting only ❤️ / 😍 | High | Track Macro‑F1 (not accuracy), use Class-Weighted CE or Focal Loss | M3, M4 |
| Top‑1 accuracy looks low (~40%) to graders | Medium | Frame around Top‑3 Accuracy + Macro‑F1 from day 1; explain emoji subjectivity | M4, M5 |
| Slow Transformer inference in Streamlit | Medium | Use `onnxruntime` or FP16/dynamic quantization, or cache model with `@st.cache_resource` | M5 |
| Twitter-to-Chat domain gap | Medium | Test honestly on curated chat/sarcasm stress set and document limitations | M1, M4 |
| GPU quota limits on Colab | Medium | Prototype on 10% subset first; use Kaggle's 30 hrs/week free GPU | M3 |

---

## 9. Final Deliverables Checklist

- [ ] Reproducible TweetEval (`emoji`) data pipeline + EDA notebook
- [ ] TF‑IDF + Logistic Regression / SVM classical baseline
- [ ] BiLSTM + GloVe scratch DL model
- [ ] At least 2 fine-tuned Transformers (general-domain vs. social-domain)
- [ ] Class-imbalance loss ablation (Standard CE vs. Weighted CE / Focal Loss)
- [ ] Test-set Macro‑F1, Top‑1/Top‑3/Top‑5 Accuracy, 20×20 confusion matrix, & error analysis
- [ ] Word-level explainability (LIME / Integrated Gradients)
- [ ] Data Card + Model Card (including generational/cultural emoji bias)
- [ ] Deployed Streamlit chat-style demo app
- [ ] Final report, slides, and demo video

---

## 10. Individual Contribution Summary (for grading)

| Member | Role | Core Skill Learned |
|---|---|---|
| M1 | Data & EDA Lead | Text cleaning, class-imbalance analysis, stress-test curation |
| M2 | NLP Preprocessing Engineer | Tokenization, GloVe alignment, PyTorch DataLoaders, sampling |
| M3 | Model & Training Engineer | BiLSTM, Transformer fine-tuning, loss ablations, experiment tracking |
| M4 | Evaluation & XAI Lead | Multi-class metrics (Top‑k, Macro‑F1), error analysis, LIME/IG, ethics |
| M5 | Deployment & PM | MLOps/CI, inference optimization, Streamlit UI, project management |
