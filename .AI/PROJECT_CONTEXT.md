# 🤖 Project Context — For AI Assistants & New Teammates

Read this before writing code for this repo. Progress tracking lives in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## What This Project Is
A 5-member university NLP project that predicts the **Top-3 emojis** (20 classes) for a short chat message. It compares a rule-based baseline, TF-IDF, BiLSTM + GloVe, and fine-tuned Transformers. The final product is a Streamlit chat demo that also highlights which words drove the prediction.
- Dataset: `cardiffnlp/tweet_eval`, subset `emoji` (Hugging Face).
- Note: the repo folder is still named `NLP-Fake-News-Detector` (the project topic changed).

## Team Contracts (do not break these)
| Item | Contract |
|---|---|
| Processed data | `data/processed/{train,val,test}.parquet` with columns `text` (str) and `label` (int `0..19`) |
| Label map | `data/processed/class_weights.json` → `id2emoji`, `id2name`, `class_weights`, `sqrt_class_weights`, `train_counts` |
| DataLoaders | `get_dataloaders(mode, batch_size, ...)` → `(train, val, test)` |
| Best model | `models/best_model/` (Hugging Face format + tokenizer) |
| Explanations | `explain(text) -> [(token, score), ...]` |
| Prediction | `predict(text, top_k=3) -> [{"emoji", "label", "prob"}, ...]` |

## Data Rules
- **Keep the official TweetEval splits.** Never merge and re-split train/val/test.
- The saved parquet files keep **casing, punctuation, and stopwords** (negation words matter). Lowercasing is only allowed inside the BiLSTM pipeline.
- `@mentions` become `@user` and URLs become `http` (this matches how `twitter-roberta-base` was trained).
- Compute class weights from **train only**.
- **Hidden leak:** raw TweetEval contains invisible `\ufe0f` characters in 83.7% of ❤ and 96.4% of ☀ tweets. `clean.py` removes them. Never train on the raw files.
- **Never** use `cardiffnlp/twitter-roberta-base-emoji` (it was already trained on this exact task).
- Main metrics are **Macro-F1** and **Top-3 accuracy**, not plain accuracy.

## Environment (Windows)
- Use the official Windows Python 3.13: `C:\Users\acer\AppData\Local\Programs\Python\Python313\python.exe`.
  **Do not** use MSYS2 Python (`C:\msys64\...`); pip can't install pandas or numpy there.
- Activate the environment: `.\.venv\Scripts\Activate.ps1`
- Jupyter kernel: `emoji-venv` ("Python 3 (.venv)").
- NLTK data lives in `.venv\nltk_data` (NLTK finds it automatically). To set it up on a new machine:
  `python -c "import nltk; nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng')"`
- pandas is 3.x: use `groupby(...).sample(...)` instead of `groupby(...).apply(lambda g: g.sample(...))`.
- Matplotlib on Windows can't draw emoji characters, so chart labels use `id2name` text instead.

## Rebuild the Data From Scratch
```powershell
python src/data/download.py   # -> data/raw/*.parquet + label_map.json
python src/data/clean.py      # -> data/processed/*.parquet + class_weights.json + cleaning_summary.json
```

## Key Numbers
- Rows after cleaning: train 44,634 · val 5,000 · test 50,000
- Word length: median 11, p95 18, max 31 → `max_length` 32 (BiLSTM) / 64 (Transformer) / 128 (multi-turn)
- Class imbalance 9.89× (❤ 20.4% … 💯 2.1%)
- Known bias: mostly 2015–2016 US Instagram cross-posts (place names like "california" and "vegas" show up in nearly every class)

## Connection to the NLP Module (`NLP-Resources/`)
| Lecture topic | Where the project covers it |
|---|---|
| Regular expressions (`words-re-and-fsa.pdf`) | `clean.py` normalization, M4 rule-based baseline |
| Morphology (`02-word-and-morphology-2026.pdf`) | M2 stemming vs. lemmatization comparison |
| Syntax / POS (`03-syntax-2025.pdf`) | M1 POS analysis (`05_pos_analysis.png`) |
| Chatbots / emotion (`08ca-and-chatbots.pdf`) | Chat-style app, multi-turn context |
| Evaluation / Kappa (`mt-evaluation.pdf`) | Fleiss' Kappa on the 5-person blind annotations |
| Embeddings, LSTM, Transformers, Hugging Face (`01-introduction-2026.pptx`) | M2 / M3 models |
