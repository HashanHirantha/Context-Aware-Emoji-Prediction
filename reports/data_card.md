# 📊 Data Card — Context-Aware Emoji Prediction

**Owner:** Member 1 (Data Engineer & EDA Lead)  
**Primary Dataset:** `cardiffnlp/tweet_eval` (`emoji` subset)  
**Secondary Dataset:** Curated Conversational Stress-Test Set (`data/stress_test.csv`)

---

## 1. Dataset Overview & Sources

### Primary Dataset — TweetEval (`emoji`)
- **Source:** Hugging Face Datasets (`cardiffnlp/tweet_eval`, subset `emoji`), originating from **SemEval-2018 Task 2: Multilingual Emoji Prediction** (Barbieri et al., 2018; TweetEval benchmark, Barbieri et al., EMNLP Findings 2020).
- **Task:** 20-class single-label text classification predicting the single emoji removed from an English tweet.
- **Official Splits:** Preserved intact (no re-merging or re-splitting) so results remain directly comparable to published benchmarks and zero test leakage occurs.
- **Reproducible Pipeline:**
  1. `python src/data/download.py` → downloads raw splits to `data/raw/` and saves `label_map.json`.
  2. `python src/data/clean.py` → applies Regex cleaning, strips hidden Unicode leakage, deduplicates `train`, computes training-only class weights, and outputs `data/processed/{train,val,test}.parquet`, `class_weights.json`, and `cleaning_summary.json`.

### Secondary Dataset — Conversational Stress-Test Set (`data/stress_test.csv`)
- **Size:** **150** manually curated chat-style messages spanning **all 20 TweetEval classes** (4–16 examples per class).
- **Schema:** `id, category, prev_msg, text, label, emoji, acceptable_labels`
- **Categories (30 samples each):**
  1. `sarcasm_irony` — sarcastic/ironic messages with surface positive words (e.g., `"Love how the Wi-Fi always dies..."`) designed to trap bag-of-words baselines.
  2. `negation` — sentences using `not`, `never`, `no`, `don't`, `can't` where naive stopword removal flips polarity.
  3. `modern_slang_chat` — modern DM/chat phrasing (2024–2026 slang, zero Twitter hashtags/locations) testing the Twitter-to-chat domain gap.
  4. `near_synonym_disambiguation` — closely related classes (❤ vs. 😍 vs. 💕 vs. 💙 vs. 💜; 📷 vs. 📸; 😉 vs. 😜).
  5. `multi_turn_ambiguous` — short ambiguous replies (e.g., `"No way!!"`, `"Finally!"`, `"Wait really?"`) paired with `prev_msg` so Member 3/4 can evaluate multi-turn context (`[Prev] [SEP] [Curr]`).
- **Inter-Annotator Agreement Support:** `data/stress_test_annotator_template.csv` contains a blind 50-row stratified sample (10 per category, labels removed) for all 5 team members to label independently so Member 4 can compute **Fleiss' Kappa** (quantifying emoji subjectivity).

---

## 2. Cleaning Decisions & Critical Leakage Discovery

### 🚨 Hidden Data Leakage Caught & Removed (`\ufe0f`)
During inspection of raw TweetEval tweets, we discovered **orphaned invisible Unicode Variation Selector-16 (`\ufe0f`) characters** left behind when TweetEval originally stripped multi-codepoint emojis `❤` (`\u2764\ufe0f`) and `☀` (`\u2600\ufe0f`):
- **83.7%** of raw class `0` (`❤`) tweets and **96.4%** of raw class `12` (`☀`) tweets contained `\ufe0f`, compared to **< 0.15%** in all other 18 classes (**99.85%** of `\ufe0f` occurrences belonged to just those 2 classes).
- Affected rows: **8,919** in `train`, **79** in `val`, and **10,513** in `test`.
- Leaving `\ufe0f` uncleaned allows Transformers and character n-gram models to cheat on ~20% of the benchmark while failing on real chat input (which never contains orphaned `\ufe0f`).
- **Fix:** `src/data/clean.py` strips `[\ufe0e\ufe0f\u200b-\u200d\ufeff]` across all splits (verified **0** remaining `\ufe0f` characters). See [00_vs16_leakage.png](figures/00_vs16_leakage.png).

### Regex Normalization Rules (`src/data/clean.py`)
| Step | Action | Rationale |
|---|---|---|
| HTML unescape | `&amp;` → `&`, `&quot;` → `"` | Clean raw Twitter text |
| Invisible Unicode strip | Remove `\ufe0f`, `\ufe0e`, zero-width chars | Eliminates severe `\ufe0f` label leak |
| Mention normalization | `@\w+` → `@user` | Matches `cardiffnlp/twitter-roberta-base` pre-training |
| URL normalization | `https?://\S+`, `www.\S+` → `http` | Matches `cardiffnlp/twitter-roberta-base` pre-training |
| Elongation taming | `([A-Za-z])\1{2,}` → `\1\1`; `([!?.])\1{3,}` → `\1\1\1` | `"sooooo"` → `"soo"` without corrupting `"good"`/`"too"` or `"..."` |
| Deduplication | Drop exact `(text, label)` duplicates in **`train` only** | Prevents memorization while preserving official `val`/`test` benchmarks |
| **Preserved intentionally** | **Stopwords (`not`, `never`), punctuation (`!`, `?`), and capitalization (`ALL CAPS`)** | Tone, negation, and emphasis are primary signals for emoji prediction |

---

## 3. Split Summary & Cross-Split Overlap

| Split | Raw Rows | `\ufe0f` Leak Rows Cleaned | Empty Dropped | Exact Dups Dropped | Conflicting-Label Texts | Final Rows |
|---|---:|---:|---:|---:|---:|---:|
| `train.parquet` | 45,000 | 8,919 | 0 | 366 | 110 | **44,634** |
| `val.parquet` | 5,000 | 79 | 0 | 0 | 5 | **5,000** |
| `test.parquet` | 50,000 | 10,513 | 0 | 0 | 35 | **50,000** |

- **Schema (all splits):** `text` (`string`, 0 nulls), `label` (`int64`, values `0..19`).
- **Cross-split exact text overlap (reported transparently for M4):**
  - `train ∩ val`: 212 unique texts
  - `train ∩ test`: 47 unique texts
  - `val ∩ test`: 17 unique texts
- **Conflicting-label texts** (e.g., 110 identical texts in `train` paired with different emojis) reflect genuine emoji subjectivity rather than corruption, so they are retained.

---

## 4. Class Distribution & Imbalance Weights (`train` Only)

The training set exhibits a **9.89×** imbalance ratio (`max / min`), with the top 3 classes (`❤`, `😍`, `😂`) accounting for **41.84%** of all training examples (see [01_class_distribution.png](figures/01_class_distribution.png)). Both inverse-frequency (`balanced`) and smoothed (`sqrt_balanced`) weights are stored in `data/processed/class_weights.json`.

| ID | Emoji | Name | Train Count | Train % | Balanced Weight | Sqrt Weight |
|---:|:---:|---|---:|---:|---:|---:|
| 0 | ❤ | Red / heavy black heart | 9,111 | 20.41% | 0.245 | 0.428 |
| 1 | 😍 | Heart eyes | 4,874 | 10.92% | 0.458 | 0.586 |
| 2 | 😂 | Tears of joy | 4,689 | 10.51% | 0.476 | 0.597 |
| 3 | 💕 | Two hearts | 2,024 | 4.54% | 1.103 | 0.909 |
| 4 | 🔥 | Fire | 2,122 | 4.75% | 1.052 | 0.888 |
| 5 | 😊 | Smiling face | 2,118 | 4.75% | 1.054 | 0.889 |
| 6 | 😎 | Sunglasses | 2,053 | 4.60% | 1.087 | 0.902 |
| 7 | ✨ | Sparkles | 2,320 | 5.20% | 0.962 | 0.849 |
| 8 | 💙 | Blue heart | 1,283 | 2.87% | 1.739 | 1.142 |
| 9 | 😘 | Blowing kiss | 1,380 | 3.09% | 1.617 | 1.101 |
| 10 | 📷 | Camera | 1,967 | 4.41% | 1.135 | 0.922 |
| 11 | 🇺🇸 | US flag | 937 | 2.10% | 2.382 | 1.336 |
| 12 | ☀ | Sun | 1,229 | 2.75% | 1.816 | 1.166 |
| 13 | 💜 | Purple heart | 978 | 2.19% | 2.282 | 1.308 |
| 14 | 😉 | Winking face | 1,221 | 2.74% | 1.828 | 1.170 |
| 15 | 💯 | Hundred points | 921 | 2.06% | 2.423 | 1.347 |
| 16 | 😁 | Grinning face | 1,341 | 3.00% | 1.664 | 1.117 |
| 17 | 🎄 | Christmas tree | 1,383 | 3.10% | 1.614 | 1.100 |
| 18 | 📸 | Camera with flash | 1,495 | 3.35% | 1.493 | 1.058 |
| 19 | 😜 | Winking tongue | 1,188 | 2.66% | 1.879 | 1.186 |

---

## 5. Sequence Length & Linguistic EDA Summary (Handoff for M2 & M3)

### Length Percentiles (`train.parquet`, see [02_length_distribution.png](figures/02_length_distribution.png))
| Metric | Min | 50th (Median) | 90th | **95th** | 99th | Max |
|---|---:|---:|---:|---:|---:|---:|
| **Words** | 1 | 11 | 17 | **18** | 21 | 31 |
| **Characters** | 6 | 75 | 94 | **96** | 101 | 139 |

- **Recommended `max_length` for Member 2:**
  - **BiLSTM (word tokens):** `32` (covers 100% of `train` messages).
  - **Transformers (subword tokens):** `64` (comfortably covers 99%+ of subword-tokenized tweets and leaves room for multi-turn `[Prev] [SEP] [Curr]` inputs up to `128`).

### Key Linguistic Findings
- **Top N-grams ([03_top_ngrams.png](figures/03_top_ngrams.png)):** Strong lexical cues exist for topical emojis (`"christmas"/"merry"` → 🎄, `"beach"/"sun"` → ☀, `"usa"` → 🇺🇸, `"lit"/"hot"` → 🔥, `"lol"` → 😂), while affectionate classes (`❤`, `😍`, `💕`) heavily overlap around `"love"`.
- **Style & Tone Signals ([04_style_signals.png](figures/04_style_signals.png)):** ALL-CAPS words spike on 🔥 (`24.4%`) and 🇺🇸 (`24.8%`); exclamation marks peak on 😘 (`30.7%`), 🎄 (`29.3%`), and 😁 (`29.2%`); question marks peak on teasing emojis 😉 (`7.1%`), 😂 (`6.1%`), and 😜 (`5.9%`).
- **Part-of-Speech Structure ([05_pos_analysis.png](figures/05_pos_analysis.png)):** Object/event emojis are heavily noun-dominant (🎄 `68.8%`, ☀ `68.6%`, 🇺🇸 `68.3%`, 📷 `67.2%` nouns), whereas conversational reaction emojis show substantially higher verb & pronoun rates (😂 `20.8%` verb / `12.2%` pronoun; 😉 `18.9%` verb / `11.3%` pronoun).

---

## 6. Known Limitations, Biases & Ethical Considerations

1. **Geographic & Platform Bias (US Instagram Cross-Posts):** Top n-gram inspection revealed `"california"`, `"los angeles"`, `"san"`, and `"vegas"` appearing across almost every emoji class, alongside a sharp character-length cliff at ~96 characters (`… @ Location`). TweetEval’s English emoji split comes predominantly from 2015–2016 US-geolocated Instagram-to-Twitter cross-posts—models trained only on it may overfit to US location names and Instagram caption phrasing.
2. **Train → Test Distribution Shift:** Several classes shift noticeably between `train` and `test` (e.g., 🔥 `4.8%` → `~7.5%`, 🇺🇸 `2.1%` → `~3.9%`, 📸 `3.3%` → `~4.9%`), making validation-only tuning insufficient without test error analysis.
3. **Closed 20-Emoji Label Space (Positive Skew):** TweetEval excludes common negative/nuanced chat emojis (😭, 😡, 🙄, 💀, 🙏). Predictions in the demo app should clearly state that recommendations are limited to 20 classes.
4. **Cultural & Generational Drift:** Emoji usage evolves quickly (e.g., modern slang and ironic usage of 😂/💀/✨ differ from 2016 Twitter). Moreover, US-specific classes (`🇺🇸`, `🎄`) reflect Western/US cultural skew.
5. **Privacy:** Usernames in TweetEval are anonymized as `@user`; no personally identifiable user accounts are stored in processed splits.

---

## 7. Team Artifacts & Verification Checklist

- [x] `src/data/download.py` — reproducible Hugging Face downloader
- [x] `src/data/clean.py` — Regex normalization, `\ufe0f` leakage removal, deduplication, class weights
- [x] `data/processed/{train,val,test}.parquet` & `class_weights.json` (git-ignored; reproducible via scripts)
- [x] `notebooks/01_eda.ipynb` — executed end-to-end with 6 figures in `reports/figures/`
- [x] `data/stress_test.csv` (150 rows, all 20 classes) & `data/stress_test_annotator_template.csv` (50 rows for Fleiss' Kappa)
- [x] `reports/data_card.md`
