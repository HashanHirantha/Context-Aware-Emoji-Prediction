# 🎯 Context-Aware Emoji Prediction

An NLP project by a 5-member team that analyzes sentence tone and context to recommend the **Top‑3 most fitting emojis** (20 classes from TweetEval) with word-level explainability and an interactive Streamlit chat demo.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full 6-week roadmap, 5-member role split, architecture ladder, and contracts.

Live progress tracker (member-wise task status): [.AI/IMPLEMENTATION_PLAN.md](.AI/IMPLEMENTATION_PLAN.md) · Context for AI assistants & new teammates: [.AI/PROJECT_CONTEXT.md](.AI/PROJECT_CONTEXT.md)

## Quick Setup

```powershell
# Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

- `src/data/` — TweetEval download, cleaning, and class-weight generation (M1)
- `src/features/` — Vocabulary, GloVe alignment, tokenizers, and PyTorch DataLoaders (M2)
- `src/models/` — BiLSTM + GloVe and Hugging Face Transformer training scripts (M3)
- `src/evaluation/` — TF-IDF baseline, multi-class metrics (Macro-F1, Top-k), LIME/Captum XAI (M4)
- `src/predict.py` & `app/app.py` — Inference wrapper and Streamlit chat app (M5)
- `notebooks/` — EDA, model experiments, and error analysis notebooks
- `reports/` — Figures, metrics, Data Card, Model Card, and final report
