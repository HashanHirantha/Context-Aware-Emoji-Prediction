# 📰 NLP Fake News Detector — Project Plan (5‑Member Team)

**Goal:** Train a deep learning model that reads a news headline or short article and classifies it as **Reliable (0)** or **Misleading (1)**, using TensorFlow/Keras with a `TextVectorization` → `Embedding` → Sequential network. Then package it as a small demo app.

**Duration:** 6 weeks (3 two‑week sprints) · **Team size:** 5 · **Repo:** `NLP-Fake-News-Detector`

---

## 1. Project Overview

| Item | Decision |
|---|---|
| Problem type | Binary text classification |
| Input | Headline (`title`) and/or short article text (`text`, truncated) |
| Output | Probability of "misleading" + label (threshold 0.5, tunable) |
| Framework | Python 3.10+, TensorFlow 2.x / Keras, pandas, scikit-learn, matplotlib |
| Primary dataset | Kaggle **Fake and Real News Dataset** (ISOT) — `clmentbisaillon/fake-and-real-news-dataset` (~44k articles) |
| Secondary / generalization dataset | Kaggle **WELFake** (`saurabhshahane/fake-news-classification`) or **LIAR** (short political statements) |
| Demo | Streamlit (or Gradio) web app: paste text → get prediction + confidence |
| Success criteria | ≥ 90% accuracy and ≥ 0.90 F1 on the *cleaned* test set; results reported on a second dataset to show generalization honestly |

> ⚠️ **Known dataset trap (everyone must know this):** In the ISOT dataset, almost every *real* article begins with `"WASHINGTON (Reuters) -"` or similar, and the `subject` column differs between classes. A model can reach ~99% by learning these shortcuts instead of language. We **must strip the Reuters/location prefix, drop `subject`/`date`, and remove duplicates** before training — otherwise results are meaningless.

---

## 2. Model Architecture (Baseline)

```python
import tensorflow as tf
from tensorflow.keras import layers

VOCAB_SIZE = 20_000
SEQ_LEN    = 200      # tokens per sample (use ~30 for headline-only)
EMBED_DIM  = 128

vectorizer = layers.TextVectorization(
    max_tokens=VOCAB_SIZE,
    output_mode="int",
    output_sequence_length=SEQ_LEN,
    standardize="lower_and_strip_punctuation",
)
vectorizer.adapt(train_texts)          # adapt ONLY on training data

model = tf.keras.Sequential([
    tf.keras.Input(shape=(1,), dtype=tf.string),
    vectorizer,
    layers.Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
    layers.GlobalAveragePooling1D(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid"),
])

model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy", tf.keras.metrics.Precision(),
                       tf.keras.metrics.Recall(), tf.keras.metrics.AUC()])
```

**Planned experiments (improvements over baseline):**
1. `Bidirectional(LSTM(64))` instead of pooling
2. `Conv1D(128, 5) + GlobalMaxPooling1D`
3. Pre‑trained GloVe embeddings (frozen → fine‑tuned)
4. Headline‑only vs. headline + text input
5. Classical baseline for comparison: TF‑IDF + Logistic Regression

---

## 3. Team Roles & Responsibilities

```mermaid
flowchart LR
    M1["M1 Data Engineer<br/>dataset + cleaning + splits"] --> M2["M2 NLP Preprocessing<br/>TextVectorization + tf.data"]
    M2 --> M3["M3 Model Engineer<br/>architecture + training"]
    M3 --> M4["M4 Evaluation Lead<br/>metrics + error analysis"]
    M3 --> M5["M5 Deployment and PM<br/>app + integration + report"]
    M4 --> M5
    M4 -. feedback .-> M1
    M4 -. feedback .-> M3
```

### 👤 Member 1 — Data Engineer & EDA Lead
**Owns:** Everything from Kaggle to clean, split CSV files.

| Task | Details |
|---|---|
| Dataset acquisition | Set up Kaggle API (`kaggle.json`), write `src/data/download.py` to fetch ISOT + secondary dataset reproducibly |
| Merging & labeling | Combine `Fake.csv` (label 1) and `True.csv` (label 0); unify schema: `title, text, label` |
| Cleaning | Remove duplicates & empty rows, strip `"CITY (Reuters) -"` prefixes, URLs, HTML, Twitter handles; drop `subject`, `date` |
| EDA | Class balance, text length distribution, top words per class, word clouds → `notebooks/01_eda.ipynb` |
| Splitting | Stratified 70 / 15 / 15 train/val/test with fixed `random_state=42`; save to `data/processed/` |
| Leakage check | Verify no duplicate titles across splits; document shortcut features found |

**Deliverables:** `download.py`, `clean.py`, `split.py`, EDA notebook, `data/processed/{train,val,test}.csv`, *Data Card* (dataset description, sources, limitations).

---

### 👤 Member 2 — NLP Preprocessing & Input Pipeline Engineer
**Owns:** Turning text into tensors efficiently and consistently.

| Task | Details |
|---|---|
| Text standardization | Custom standardize function (lowercase, remove punctuation/numbers, optional stopword handling) usable *inside* the TF graph |
| TextVectorization | Tune `max_tokens` (10k / 20k / 50k) and `output_sequence_length` (based on length percentiles from M1's EDA, e.g. 95th percentile) |
| tf.data pipeline | `tf.data.Dataset.from_tensor_slices` → shuffle → batch(64) → cache → prefetch(AUTOTUNE) |
| Input variants | Build pipelines for: headline‑only, text‑only (truncated), headline + text concatenated |
| Vocabulary export | Save vocabulary & vectorizer config so the deployed model uses the identical preprocessing |
| Pre‑trained embeddings | Download GloVe (100d), build embedding matrix aligned to the vocabulary for M3 |

**Deliverables:** `src/features/preprocess.py`, `src/features/pipeline.py`, `vocab.txt`, GloVe embedding matrix (`.npy`), short doc on chosen hyper‑parameters and why.

---

### 👤 Member 3 — Model Architecture & Training Engineer
**Owns:** Building, training, and tuning the neural networks.

| Task | Details |
|---|---|
| Baseline model | Implement the Sequential model from Section 2 in `src/models/build.py` |
| Training script | `src/models/train.py` with config file (YAML/JSON) for hyper‑parameters; callbacks: `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`, `TensorBoard` |
| Experiments | Run the 5 planned variants (pooling, BiLSTM, Conv1D, GloVe, input variants) |
| Hyper‑parameter tuning | Embedding dim, dropout, learning rate, batch size (optionally KerasTuner) |
| Experiment tracking | Log every run (params + val metrics) to `experiments/results.csv` (or MLflow / Weights & Biases) |
| Model export | Save best model as `models/best_model.keras` — **end‑to‑end** (accepts raw strings) |

**Deliverables:** model + training code, training curves (loss/accuracy), experiment log, saved best model.

---

### 👤 Member 4 — Evaluation, Error Analysis & Responsible AI Lead
**Owns:** Proving whether the model actually works — and where it fails.

| Task | Details |
|---|---|
| Classical baseline | TF‑IDF + Logistic Regression (scikit‑learn) as a reference point the DL model must beat |
| Metrics | Accuracy, Precision, Recall, F1, ROC‑AUC, PR curve, confusion matrix on the **held‑out test set only** |
| Threshold tuning | Choose decision threshold on validation set (e.g. maximize F1 or favour recall) |
| Error analysis | Inspect 50+ false positives / false negatives; categorize error types (satire, opinion pieces, short headlines, etc.) |
| Shortcut / robustness tests | Test with Reuters prefix re‑added vs. removed; paraphrased headlines; cross‑dataset test on WELFake/LIAR |
| Explainability | Word‑level importance (e.g. LIME or occlusion) for sample predictions |
| Ethics section | Limitations, bias (political topic skew, time period 2015–2018), misuse risks, "not a fact‑checker" disclaimer |

**Deliverables:** `src/evaluation/evaluate.py`, `notebooks/03_error_analysis.ipynb`, metrics table comparing all models, plots, *Model Card*.

---

### 👤 Member 5 — Deployment, Integration & Project Manager
**Owns:** Repo health, integration, the demo app, and the final report/presentation.

| Task | Details |
|---|---|
| Project management | Set up GitHub Projects/Trello board, run weekly stand‑ups, track milestones below |
| Repo setup | Folder structure, `requirements.txt`, `.gitignore` (exclude data & models), branch protection, PR template |
| CI | GitHub Actions: lint (`flake8`/`black`) + smoke tests (`pytest`) on every PR |
| Inference module | `src/predict.py` — load `best_model.keras`, `predict(text) -> {label, confidence}` |
| Demo app | Streamlit app (`app/app.py`): text box, prediction, confidence bar, example headlines, disclaimer |
| Packaging | Optional Dockerfile; deploy to Streamlit Community Cloud / Hugging Face Spaces |
| Documentation | `README.md` (setup, how to train, how to run app), final report, presentation slides, demo video |

**Deliverables:** working app, CI pipeline, README, final report & slides.

---

## 4. Timeline (6 Weeks)

| Week | M1 Data | M2 Preprocessing | M3 Model | M4 Evaluation | M5 Deploy/PM |
|---|---|---|---|---|---|
| **1** | Kaggle setup, download, merge | Study TextVectorization, draft standardize fn | Prototype baseline on raw sample | Define metrics, build TF‑IDF baseline plan | Repo, board, env, CI skeleton |
| **2** | Cleaning, leakage removal, EDA, splits ✅ | Vectorizer tuning, tf.data pipeline ✅ | Baseline training script | TF‑IDF + LogReg baseline results | `predict.py` stub, README v1 |
| **3** | Secondary dataset cleaning | Input variants, GloVe matrix | Baseline trained on clean data ✅ | Evaluate baseline, first error analysis | Streamlit skeleton with dummy model |
| **4** | Support M4 with data fixes | Support M3, pipeline optimizations | BiLSTM / Conv1D / GloVe experiments | Cross‑dataset & robustness tests | Integrate real model into app |
| **5** | Data card, help with report | Preprocessing doc, unit tests | Hyper‑parameter tuning, export best model ✅ | Final metrics, explainability, model card ✅ | Deploy app, end‑to‑end testing ✅ |
| **6** | Report: data section | Report: preprocessing section | Report: modeling section | Report: results & ethics section | Assemble report, slides, demo video, rehearsal 🎤 |

### Milestones

| # | Milestone | Due | Owner(s) |
|---|---|---|---|
| M‑1 | Clean, split dataset committed | End of Week 2 | M1 |
| M‑2 | Input pipeline + baseline model trained | End of Week 3 | M2, M3 |
| M‑3 | All experiments done, best model chosen | End of Week 5 | M3, M4 |
| M‑4 | App deployed with best model | End of Week 5 | M5 |
| M‑5 | Final report, slides, demo | End of Week 6 | All |

---

## 5. Interfaces Between Members (Contracts)

Agree on these early so people can work in parallel:

| From → To | Artifact | Format |
|---|---|---|
| M1 → M2, M3, M4 | `data/processed/train.csv`, `val.csv`, `test.csv` | Columns: `title, text, label` (0 = reliable, 1 = misleading) |
| M2 → M3 | `get_datasets(input_mode, batch_size)` function + `build_vectorizer()` | Returns `tf.data.Dataset` of `(string, int)` |
| M2 → M3 | `embeddings/glove_matrix.npy` | shape `(VOCAB_SIZE, 100)` |
| M3 → M4, M5 | `models/best_model.keras` | Accepts raw string tensor, outputs probability |
| M4 → M5 | `reports/metrics.json`, plots in `reports/figures/` | JSON + PNG |
| M5 → all | `src/predict.py::predict(text)` | `{"label": "Misleading", "confidence": 0.93}` |

---

## 6. Repository Structure

```
NLP-Fake-News-Detector/
├── data/
│   ├── raw/                 # Kaggle downloads (git-ignored)
│   └── processed/           # train/val/test CSVs (git-ignored or DVC)
├── notebooks/
│   ├── 01_eda.ipynb                 (M1)
│   ├── 02_model_experiments.ipynb   (M3)
│   └── 03_error_analysis.ipynb      (M4)
├── src/
│   ├── data/        download.py, clean.py, split.py        (M1)
│   ├── features/    preprocess.py, pipeline.py             (M2)
│   ├── models/      build.py, train.py, config.yaml        (M3)
│   ├── evaluation/  evaluate.py, baseline_tfidf.py         (M4)
│   └── predict.py                                          (M5)
├── app/app.py                                              (M5)
├── models/                  # saved .keras models (git-ignored)
├── experiments/results.csv                                 (M3)
├── reports/figures/, metrics.json, final_report.md         (M4, M5)
├── tests/                                                  (all)
├── requirements.txt, .gitignore, README.md                 (M5)
└── PROJECT_PLAN.md
```

---

## 7. Collaboration Workflow

- **Branching:** `main` (protected) ← `dev` ← feature branches `m1/cleaning`, `m3/bilstm`, etc.
- **Pull requests:** every PR needs **1 reviewer** from another member + passing CI.
- **Meetings:** 15‑min stand‑up twice a week; 1‑hour sprint review/planning every 2 weeks.
- **Communication:** one group channel (Discord/WhatsApp/Slack) + GitHub Issues for tasks.
- **Reproducibility:** fixed seeds (`tf.random.set_seed(42)`, `np.random.seed(42)`), pinned `requirements.txt`, configs in YAML.
- **Compute:** Google Colab / Kaggle Notebooks (free GPU) for training; models shared via Google Drive or GitHub Releases.

---

## 8. Risks & Mitigation

| Risk | Impact | Mitigation | Owner |
|---|---|---|---|
| Shortcut learning (Reuters prefix, subject column) gives fake 99% accuracy | High | Strip prefixes, drop metadata, robustness tests | M1, M4 |
| Model doesn't generalize to new news sources | High | Cross‑dataset evaluation, report honestly, mix datasets | M4 |
| Overfitting | Medium | Dropout, EarlyStopping, validation monitoring | M3 |
| Train/serve preprocessing mismatch | Medium | Keep `TextVectorization` **inside** the saved model | M2, M3 |
| Member blocked waiting on another | Medium | Interface contracts (Section 5) + dummy data/stub models early | M5 |
| Limited GPU | Low | Small models train fine on CPU; use Colab/Kaggle GPU | M3 |

---

## 9. Final Deliverables Checklist

- [ ] Clean, reproducible data pipeline (Kaggle → splits)
- [ ] `TextVectorization` + `Embedding` Sequential baseline model
- [ ] At least 3 improved model variants with comparison table
- [ ] TF‑IDF + Logistic Regression classical baseline
- [ ] Test‑set metrics, confusion matrix, ROC curve, error analysis
- [ ] Cross‑dataset generalization result
- [ ] Data Card + Model Card (limitations & ethics)
- [ ] Deployed Streamlit/Gradio demo
- [ ] README with setup & usage instructions
- [ ] Final report (each member writes their section) + presentation + demo video

---

## 10. Individual Contribution Summary (for grading)

| Member | Role | Core Skill Learned |
|---|---|---|
| M1 | Data Engineer & EDA Lead | Data cleaning, leakage detection, EDA |
| M2 | NLP Preprocessing Engineer | Tokenization, TextVectorization, tf.data, embeddings |
| M3 | Model & Training Engineer | Keras model design, training, tuning |
| M4 | Evaluation & Responsible AI Lead | Metrics, error analysis, explainability, ethics |
| M5 | Deployment & Project Manager | MLOps basics, app building, CI, project management |
