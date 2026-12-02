# Context-Aware Toxic Comment Detection

A two-phase comparative NLP investigation on the **Google Civil Comments** dataset (`google/civil_comments`) examining how neural architectures (Phase 1) and pretrained transformers (Phase 2: DistilBERT) handle word order, negation, quotations, and longer-range context—with the primary objective of **reducing false positives while retaining toxic-comment recall**.

> **Scope & Disclaimer:** This is an educational research investigation using public data (`CC0-1.0`). It is **not** a deployed moderation system and should only be viewed as decision-support research requiring human review.

---

## 1. Repository Structure

```text
.
├── Vandana_Phase1_Context-Aware Toxic Comment Detection.ipynb   # Phase 1: EDA, leakage checks, ANN, CNNs, LSTM, GRU, Attention LSTM
├── Vandana_Phase2_Context-Aware Toxic Comment Detection.ipynb   # Phase 2: DistilBERT fine-tuning, validation threshold tuning, test eval
├── Vandana_Context_Aware_Toxic_Comment_Detection_Summary.docx   # Written two-phase project summary report
├── 21501408-Toxic_Comment_Mini_Use_Case (1).docx                # Project specification and evaluation protocol
├── src/
│   ├── parquet_ingestion.py                                     # Direct PyArrow/pandas Parquet loader & split leakage audit
│   └── reproducibility.py                                       # Global random-seed setter (Python, NumPy, TF, PyTorch, HF)
├── requirements.txt                                             # Python dependencies for Phase 1 & Phase 2
├── environment.yml                                              # Conda environment specification
├── .gitignore                                                   # Excludes raw Parquet/CSV datasets & model checkpoints from Git
└── README.md
```

---

## 2. Environment Setup & Random Seeds

### Option A: `pip` + `venv`
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: Conda (`environment.yml`)
```bash
conda env create -f environment.yml
conda activate context-toxic-comments
```

### Random Seeds & Reproducibility
- **Recorded notebook seeds:**
  - Phase 1 used `random_state=42` for `train_test_split` and `.sample(..., random_state=42)`, but did **not** set global TensorFlow/NumPy/Python seeds before Keras training (explaining run-to-run variance between compiled summary tables and individual cell re-runs).
  - Phase 2 used `seed=42` when shuffling the `train` and `validation` splits (`dataset["train"].shuffle(seed=42)`).
- **Recommended deterministic setup before running either notebook:**
  ```python
  from src.reproducibility import set_global_seed
  SEED = set_global_seed(42)
  ```
- **Hardware used in recorded runs:**
  - Phase 1: Local CPU (TensorFlow `2.21.0`, Windows native Python).
  - Phase 2: Kaggle **Tesla T4 GPU** (PyTorch + Hugging Face `Trainer`, `fp16=True`).

---

## 3. Dataset Acquisition & Parquet Ingestion

- **Official Dataset:** [`google/civil_comments`](https://huggingface.co/datasets/google/civil_comments) (Language: English; License: `CC0-1.0`).
- **Official Parquet Files** ([Hugging Face `data/` tree](https://huggingface.co/datasets/google/civil_comments/tree/main/data), ~422 MB total):

| Parquet Shard | Split | Rows | Non-Toxic (`toxicity < 0.5`) | Toxic (`toxicity >= 0.5`) | Role |
|---|---|---:|---:|---:|---|
| `train-00000-of-00002.parquet`<br>`train-00001-of-00002.parquet` | `train` | 1,804,874 | 1,660,540 (92.00%) | 144,334 (8.00%) | Training only |
| `validation-00000-of-00001.parquet` | `validation` | 97,320 | 89,649 (92.12%) | 7,671 (7.88%) | Model selection & threshold tuning |
| `test-00000-of-00001.parquet` | `test` | 97,320 | 89,543 (92.01%) | 7,777 (7.99%) | Final held-out evaluation only |

- **Fields:** `text` (string) and 7 continuous annotation scores in `[0, 1]`: `toxicity`, `severe_toxicity`, `obscene`, `threat`, `insult`, `identity_attack`, `sexual_explicit`.
- **Binary Target Definition:** `target = 1` if `toxicity >= 0.5`, else `0` (continuous `toxicity` is retained; near-threshold cases are inherently ambiguous).

> **GitHub Rule:** Never commit raw `.parquet` files, derived `.csv` exports (`civil_comments_cleaned.csv`, `civil_comments_final.csv`), or saved model checkpoints (`distilbert_toxic_model/`). These are excluded in `.gitignore`.

### Method 1: Direct Local Parquet Ingestion (`pyarrow` / `pandas`)
Download the four Parquet files into a local `data/` directory (e.g., via `huggingface-cli download google/civil_comments --repo-type dataset --local-dir data`) and run:

```python
from src.parquet_ingestion import load_local_parquet_splits, add_binary_target, audit_split_quality

splits = load_local_parquet_splits("data")
train_df = add_binary_target(splits["train"])
val_df = add_binary_target(splits["validation"])
test_df = add_binary_target(splits["test"])

report, summary = audit_split_quality(train_df, val_df, test_df)
print(report.to_string(index=False))
```

Or via CLI:
```bash
python -m src.parquet_ingestion --data-dir data
```

### Method 2: Hugging Face `datasets` Streaming/Caching (Used in Notebooks)
```python
from datasets import load_dataset

ds = load_dataset("google/civil_comments")
train_df = ds["train"].to_pandas()
```

---

## 4. EDA, Preprocessing Decisions & Data Leakage Checks

### Exploratory Data Analysis (Phase 1 Working Sample)
In Phase 1, the first `50,000` training rows were extracted for detailed EDA and cleaning:
- **Missing / Empty Values:** `0` nulls across all 8 columns; `0` empty/whitespace-only texts; `2` comments with leading/trailing whitespace (trimmed).
- **Length Distribution (on 48,965 rows after overlap removal):**
  - Mean word count: `54.66` (median `38`, max `317`, 99th percentile `180` words).
  - Sequence retention: `64` words (`68.84%`), `128` words (`88.84%`), `160` words (`94.72%`), `180` words (`99.11%`), `256` words (`99.99%`).
- **Contextual Pattern Prevalence (48,965 rows):**
  - Comments containing quotation marks (`'` or `"`): `29,448` (`6.67%` toxic among quoted comments).
  - Comments matching negation patterns (`not`, `no`, `never`, `n't`, `cannot`, etc.): `26,236` (`6.77%` toxic).
  - Comments with both quotation marks and negation: `20,404` (`6.74%` toxic).
  - Comments matching explicit sarcasm phrases: `166` (`5.42%` toxic).
  - Comments containing URLs: `1,671`; comments containing HTML tags: `37`.
- **Label Correlation:** `toxicity` correlates most strongly with `insult` (`0.92`) and `obscene` (`0.54`).

### Data Leakage & Deduplication Audit
1. **Exact Row Deduplication (Phase 1):** Removed `639` exact duplicate rows (`50,000` -> `49,361`).
2. **Cross-Split Overlap Removal (Phase 1):** Audited exact `text` overlap against the full Hugging Face `validation` (`97,320` rows) and `test` (`97,320` rows) splits:
   - Overlap with `validation`: `289` rows (`0.5855%`: `273` non-toxic, `16` toxic).
   - Overlap with `test`: `295` rows (`0.5976%`).
   - Combined union overlap removed: `396` rows (`0.8023%`) -> `48,965` rows (`0` remaining overlap).
3. **Conflicting Duplicate-Text Consolidation (Phase 1):** Identified `212` rows across `100` duplicate-text groups (`97` groups with differing continuous toxicity scores; `13` groups / `28` rows with conflicting binary targets). Consolidated by grouping on `text`, averaging the 7 continuous annotation scores, and recomputing `target = (toxicity >= 0.5)` -> **`48,853` unique comments**:
   - Non-toxic (`0`): `45,595` (`93.33%`)
   - Toxic (`1`): `3,258` (`6.67%`) — **13.99 : 1 imbalance ratio**
4. **Split Isolation:**
   - **Phase 1:** Stratified 80/20 split (`random_state=42`) on the `48,853` unique comments -> `39,082` train (`36,476` non-toxic / `2,606` toxic) and `9,771` validation (`9,119` non-toxic / `652` toxic).
   - **Phase 2:** Used original Hugging Face splits directly without mixing: `50,000` shuffled train rows (`seed=42`), `10,000` shuffled validation rows (`seed=42`), and all `97,320` untouched test rows.

### Preprocessing Decisions
| Element | Phase 1 Decision | Phase 2 Decision | Rationale |
|---|---|---|---|
| **Original text** | Preserved (`original_text`) | Raw `text` passed to tokenizer | Enables contextual error analysis on unaltered comments |
| **Whitespace** | `.str.strip()` | Handled by WordPiece tokenizer | Removes leading/trailing noise without altering tokens |
| **Casing** | Lowercased inside Keras `Tokenizer` | Uncased (`distilbert-base-uncased`) | Reduces vocabulary sparsity |
| **Punctuation & Quotes** | Preserved in raw text; default Keras `Tokenizer` filters apply during integerization | Preserved in input text | Essential for identifying quoted vs. direct speech in qualitative review |
| **Negation & Stop words** | **Not removed** | **Not removed** | Removing `"not"`, `"never"`, `"no"`, or pronouns flips toxicity polarity |
| **Vocabulary / Max Len** | `num_words=20,000` (`<OOV>`), fit on `X_train` only (`51,182` total tokens); `maxlen=180` (99.11% coverage) | `distilbert-base-uncased` WordPiece; `max_length=128` (`truncation=True`, dynamic padding) | Balances context coverage vs. CPU/T4 memory limits |
| **Class Imbalance** | Balanced `class_weight` (`{0: 0.5357, 1: 7.4985}`) | Weighted `CrossEntropyLoss` (`[0.5429, 6.3323]`) | Prevents collapsing to majority-class predictions |

---

## 5. Model Architecture Summaries

### Phase 1 — Neural Architectures (Keras / TensorFlow)
All Phase 1 models share `Embedding(input_dim=20000, output_dim=64)` over `maxlen=180`, followed by `Dense(64, activation="relu")`, `Dropout(0.3)`, and `Dense(1, activation="sigmoid")`, trained with `Adam(lr=0.001)`, `binary_crossentropy`, `batch_size=128`, `epochs=5`, and `EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)`:

| Model | Core Sequence / Pooling Mechanism | Total Params |
|---|---|---:|
| **ANN** | `GlobalAveragePooling1D()` (order-agnostic bag-of-embeddings baseline) | 1,284,225 |
| **CNN – Kernel 2** | `Conv1D(128, kernel_size=2, activation="relu")` -> `GlobalMaxPooling1D()` | 1,304,833 |
| **CNN – Kernel 3** | `Conv1D(128, kernel_size=3, activation="relu")` -> `GlobalMaxPooling1D()` | 1,313,025 |
| **CNN – Kernel 5** | `Conv1D(128, kernel_size=5, activation="relu")` -> `GlobalMaxPooling1D()` | 1,329,409 |
| **Two-Layer CNN** | `Conv1D(128, k=3)` -> `Conv1D(64, k=3)` -> `GlobalMaxPooling1D()` | 1,333,569 |
| **LSTM** | `LSTM(64)` | 1,317,249 |
| **GRU** | `GRU(64)` | 1,309,185 |
| **Attention LSTM** | `LSTM(64, return_sequences=True)` -> self-`Attention()` -> `GlobalAveragePooling1D()` | 1,317,249 |

### Phase 2 — Pretrained Transformer (`distilbert-base-uncased`)
- **Model:** `AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)` (6-layer uncased DistilBERT encoder + pre-classifier & linear classification head).
- **Training Configuration:** Custom `WeightedTrainer` (`CrossEntropyLoss(weight=class_weights)`), `learning_rate=2e-5`, `per_device_train_batch_size=16`, `per_device_eval_batch_size=16`, `num_train_epochs=2`, `weight_decay=0.01`, `fp16=True`, `eval_strategy="epoch"`, `save_strategy="epoch"`, `load_best_model_at_end=True`, `metric_for_best_model="f1"`.

---

## 6. Reproducible Results Tables

### 6.1 Phase 1 Validation Results (`n = 9,771`: 9,119 Non-Toxic, 652 Toxic)

The table below reflects the **compiled Phase 1 summary** recorded in Cell 450 of the Phase 1 notebook and Table 0 of the Summary Report (at threshold `0.5` for positive toxic class `1`):

| Model | Precision | Recall | F1-Score | FPR | FNR | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ANN** | 0.2119 | 0.5966 | 0.3127 | 0.1587 | 0.4034 | 1,447 | 263 |
| **CNN – Kernel 2** | 0.3861 | 0.6963 | 0.4967 | 0.0792 | 0.3037 | 722 | 198 |
| **CNN – Kernel 3** | **0.5249** | 0.5491 | 0.5367 | **0.0355** | 0.4509 | **324** | 294 |
| **CNN – Kernel 5** | 0.4619 | 0.6411 | **0.5369** | 0.0534 | 0.3589 | 487 | 234 |
| **Two-Layer CNN** | 0.4086 | 0.6380 | 0.4982 | 0.0660 | 0.3620 | 602 | 236 |
| **LSTM** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0 | 652 |
| **GRU** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0 | 652 |
| **Attention LSTM** | 0.3256 | **0.7132** | 0.4471 | 0.1056 | **0.2868** | 963 | **187** |

> **Reproducibility Audit Note:** In `Vandana_Phase1_Context-Aware Toxic Comment Detection.ipynb`, individual model cells were later re-executed without a global TF/NumPy seed, producing slightly different cell-level outputs before the hardcoded Cell 450 table:
> - **ANN** (Cell 317): `P=0.6000, R=0.0046, F1=0.0091, FP=2, FN=649` (after removing `mask_zero=True`)
> - **CNN K3** (Cell 341): `P=0.4774, R=0.5982, F1=0.5310, FPR=0.0468, FP=427, FN=262` (also peaked at `F1=0.5504, FPR=0.0342` at threshold `0.7` in Cell 346)
> - **CNN K5** (Cell 364): `P=0.5063, R=0.5567, F1=0.5303, FPR=0.0388, FP=354, FN=289`
> - **CNN K2** (Cell 371): `P=0.4371, R=0.6396, F1=0.5193, FPR=0.0589, FP=537, FN=235`
> - **Two-Layer CNN** (Cell 390): `P=0.3519, R=0.6779, F1=0.4633, FPR=0.0893, FP=814, FN=210`
> - **LSTM** (Cell 409): `FP=10, FN=652, P=0.00, R=0.00` (probabilities tightly clustered around `0.494`)
> - **GRU** (Cell 423): `FP=2, FN=652, P=0.00, R=0.00` (probabilities tightly clustered around `0.495`)
> - **Attention LSTM** (Cell 440): `P=0.3690, R=0.6181, F1=0.4622, FPR=0.0756, FP=689, FN=249` (reached `F1=0.5173, FPR=0.0413` at threshold `0.7` in Cell 443)
>
> Calling `set_global_seed(42)` from `src/reproducibility.py` and computing tables dynamically from saved prediction arrays eliminates this drift.

### 6.2 Phase 2 Training & Validation Threshold Selection (`n = 10,000`)

**Epoch Training Log (Summary Report Table 1):**
| Epoch | Training Loss | Validation Loss | Accuracy | Precision | Recall | F1-Score |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.361857 | 0.324460 | 0.9334 | 0.564126 | 0.777503 | 0.653846 |
| 2 | 0.242447 | 0.342703 | 0.9329 | 0.560633 | 0.788628 | 0.655367 |

**Validation Threshold Sweep (Phase 2 Cell 59):**
- **Primary decision rule:** Select the threshold on validation data maximizing F1 while reducing false positives (`FPR`). Threshold `0.7` achieved both the highest validation F1 (`0.6667`) and lowest FPR (`0.0415`) among tested thresholds.

| Threshold | Precision | Recall | F1-Score | FPR | FNR | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.5019 | 0.8282 | 0.6250 | 0.0724 | 0.1718 | 665 | 139 |
| 0.4 | 0.5309 | 0.8059 | 0.6402 | 0.0627 | 0.1941 | 576 | 157 |
| 0.5 | 0.5606 | 0.7886 | 0.6554 | 0.0544 | 0.2114 | 500 | 171 |
| 0.6 | 0.5824 | 0.7602 | 0.6595 | 0.0480 | 0.2398 | 441 | 194 |
| **0.7 (Selected)** | **0.6096** | **0.7355** | **0.6667** | **0.0415** | **0.2645** | **381** | **214** |

### 6.3 Phase 2 Final Test Evaluation (`n = 97,320`, Threshold = `0.7`)

| Test Metric | Value | Confusion Matrix Counts | Value |
|---|---:|---|---:|
| **Accuracy** | 0.9384 | **True Negatives (TN)** | 85,685 |
| **Precision** | 0.5937 | **False Positives (FP)** | 3,858 |
| **Recall** | 0.7250 | **False Negatives (FN)** | 2,139 |
| **F1-Score** | **0.6528** | **True Positives (TP)** | 5,638 |
| **False Positive Rate (FPR)** | 0.0431 | **Total Test Samples** | 97,320 |
| **False Negative Rate (FNR)** | 0.2750 | | |

### 6.4 Indicative Phase 1 vs. Phase 2 Comparison

| Phase & Model | Evaluation Split (`n`) | Threshold | Precision | Recall | F1-Score | FPR | FNR |
|---|---|---:|---:|---:|---:|---:|---:|
| Phase 1 — ANN | Custom Val (9,771) | 0.5 | 0.2119 | 0.5966 | 0.3127 | 0.1587 | 0.4034 |
| Phase 1 — CNN Kernel 3 | Custom Val (9,771) | 0.5 | 0.5249 | 0.5491 | 0.5367 | **0.0355** | 0.4509 |
| Phase 1 — CNN Kernel 5 | Custom Val (9,771) | 0.5 | 0.4619 | 0.6411 | 0.5369 | 0.0534 | 0.3589 |
| Phase 1 — Attention LSTM | Custom Val (9,771) | 0.5 | 0.3256 | 0.7132 | 0.4471 | 0.1056 | 0.2868 |
| **Phase 2 — DistilBERT (Fine-Tuned)** | **Official Test (97,320)** | **0.7** | **0.5937** | **0.7250** | **0.6528** | 0.0431 | **0.2750** |

> **Comparison Caveat:** Phase 1 models were evaluated on a 20% validation split (`9,771` rows, `6.67%` toxic) derived from the first 50k cleaned training rows, whereas Phase 2 DistilBERT was evaluated on the full official held-out test split (`97,320` rows, `7.99%` toxic). This is an indicative project-level comparison rather than a controlled head-to-head benchmark on identical test indices.

---

## 7. Contextual Case Studies (Observed Error Analysis)

Qualitative inspection of validation errors recorded in `Vandana_Phase1_Context-Aware Toxic Comment Detection.ipynb` reveals clear contextual failure modes behind the aggregate metrics:

1. **Quoted / Attributed Criticism Triggering Keyword Detectors (False Positive):**
   - *Observed comment (Val idx 20, flagged by CNN K2/K3/K5 & Attention LSTM):* `"While I disagree with what I think you are saying, I think your comment is a great example of the right to free speech that doesn't bully. You get to say you think we of the left are dumb, and that Paul Krugman is uncivil. Hooray first amendment."` (`actual = 0`, `predicted = 1`).
   - *Diagnosis:* Local n-gram filters (`Conv1D` + `GlobalMaxPooling1D`) and single-layer self-attention latch onto `"dumb"` and `"uncivil"` without resolving the reporting frame (`"You get to say you think..."`) or the explicit endorsement of non-bullying discourse.
2. **Colloquial Idioms & Metaphors in Policy Debates (False Positive):**
   - *Observed comment (Val idx 16, flagged by CNN K2/K3/K5 & Two-Layer CNN):* `"Having actually just read his 2012 essay on the subject rather than the dumb-downed synopsis..."` (`actual = 0`, `predicted = 1`).
   - *Observed comment (Val idx 11, flagged by Two-Layer CNN):* `"...suck up billions of our state or federal dollars... large carcass pile of failed mega-projects..."` (`actual = 0`, `predicted = 1`).
   - *Diagnosis:* Words like `"dumb-downed"`, `"suck up"`, and `"carcass"` carry high toxic association in bag-of-ngrams representations even when used figuratively in civic/policy commentary.
3. **Slang & Abbreviations Without Hostile Intent (False Positive):**
   - *Observed comment (Val idx 25, flagged by Attention LSTM):* `"Your right, FUBAR, comes to mind."` (`actual = 0`, `predicted = 1`).
   - *Diagnosis:* High-weight slang tokens trigger toxicity despite being used to characterize a situation rather than attack a person.
4. **Heated Personal Disagreement Near the Annotation Boundary (Ambiguous False Positive):**
   - *Observed comment (Val idx 6595, flagged by ANN):* Sharp political/healthcare exchange containing `"no-good, diseased ass"` and `"You socialist, you"` (`actual = 0`, `predicted = 1`).
   - *Diagnosis:* Illustrates crowd-annotator subjectivity around `toxicity = 0.5`; harsh rhetoric can be annotated below `0.5` while still appearing toxic to lexical models.
5. **End-Loaded Political Insults in Long Comments (False Negative):**
   - *Observed comment (Val idx 0 in Attention LSTM FN output):* `"The legislature never checks fact before proposing and sometimes passing bills... Throw the bums out!"` (`actual = 1`, `predicted = 0`).
   - *Diagnosis:* Long neutral policy context dilutes the final three-word insult when pooled across the full sequence (`GlobalAveragePooling1D` over self-attention outputs).

---

## 8. Limitations & Responsible Use

### Key Limitations
1. **Subset Training & Hardware Constraints:** Both phases trained on ~50k training rows (`~2.7%` of the 1.80M `train` split) due to local CPU and Kaggle T4 GPU constraints.
2. **Non-Identical Evaluation Protocols:** Phase 1 evaluated on a 9,771-row validation subset without testing on `ds["test"]`, whereas Phase 2 evaluated on all 97,320 test comments.
3. **Unimplemented Protocol Items in Current Notebooks:**
   - Phase 1 and Phase 2 comparison tables do not yet report **Macro F1** or **PR-AUC** across all models in the final summary tables (though Keras `AUC(curve="PR")` was tracked during Phase 1 training).
   - Phase 2 includes the fine-tuned DistilBERT model (`distilbert-base-uncased`) but does not yet include a **frozen-encoder baseline** or a full Phase 2 contextual FP/FN case-study extraction cell on the test set.
   - Phase 1 RNNs (`LSTM` and `GRU`) collapsed near `p ≈ 0.49` at threshold `0.5` under class-weighted BCE and require learning-rate tuning, gradient clipping, or bidirectional/stacked architectures.
4. **Sequence Truncation (`128` / `180` tokens):** DistilBERT truncated inputs at 128 subword tokens (`max_length=128`), which can clip toxic or mitigating context appearing late in long comments.
5. **Label Subjectivity & Demographic Bias:** Human toxicity ratings reflect annotator disagreement and potential sensitivity to identity terms, reclaimed language, quotations, and sarcasm.

### Responsible-Use Guidelines
- **Human-in-the-Loop Support Only:** Predictions must **never** be used as sole automated grounds to delete comments, ban accounts, or penalize users.
- **False-Positive Harm:** Suppressing legitimate disagreement, reporting, or quoted speech chills lawful expression—hence threshold tuning (e.g., validation-selected `0.7`) should explicitly balance precision/FPR against recall.
- **Content Minimization:** When presenting error analyses, reproduce only minimal excerpts necessary to illustrate linguistic failure modes.

---

## 9. References

1. Google Jigsaw / Civil Comments Dataset on Hugging Face: [https://huggingface.co/datasets/google/civil_comments](https://huggingface.co/datasets/google/civil_comments) (`CC0-1.0`)
2. DistilBERT Base Uncased: [https://huggingface.co/distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased)
3. Project Notebooks: [Phase 1 Notebook](Vandana_Phase1_Context-Aware%20Toxic%20Comment%20Detection.ipynb), [Phase 2 Notebook](Vandana_Phase2_Context-Aware%20Toxic%20Comment%20Detection.ipynb)
