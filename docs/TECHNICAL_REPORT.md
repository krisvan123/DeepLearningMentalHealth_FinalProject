# MindCare: Transformer-based Mental Health Text Classification for Early Self-Reflection Support

**Course:** COMP6826001 – Deep Learning · **Final Project** · Academic Year 2026/2027 (Odd)

**Team members:** Kristian Novan (2802458560) · Justin Lysander (2802418651) · Laurentius Matthew (2802447172) · Bonaventura Gregy Nathaniel Senna (2802448723)

**Repository:** https://github.com/krisvan123/DeepLearningMentalHealth_FinalProject

---

## Abstract

Many people describe emotional distress in writing long before they talk to a professional, but counseling services cannot read every message they receive. This project builds MindCare, a working web application that classifies an English text into one of four source-defined categories (Anxiety, Depression, Normal, Suicidal) using a compact pretrained BERT encoder (2 layers, hidden size 128, 4.4 M parameters) fully fine-tuned with PyTorch. The public Mental Health Text Classification Dataset (CC BY 4.0) was deduplicated, cleaned of conflicting labels and split into 41,156 training, 7,263 validation and 992 test texts. A baseline trained on an 8,000-text subset reached a test macro-F1 of 0.586; training on the full data raised it to 0.738. Among learning rates of 2 × 10⁻⁵, 5 × 10⁻⁵ and 1 × 10⁻⁴, the highest rate gave the best validation macro-F1 (0.798) and was selected; it reached 0.744 test macro-F1 and raised Suicidal recall from 0.61 to 0.72. On the same test set it outperformed two comparison models, TF-IDF + logistic regression (0.696) and a Bi-LSTM trained from scratch (0.661). Halving the input length to 64 tokens cut training time by 43% but cost 0.04 test macro-F1. Error analysis shows a length shortcut: training texts labelled Normal are short, so long Normal posts are often misread as distress. The most frequent error is Suicidal text predicted as Depression, which matters because it is the costliest error for the intended use. The model runs entirely in the browser through ONNX (≈18 MB) with a median single-message latency of ≈0.8 ms on CPU. Results support MindCare as an academic prototype for self-reflection and triage research, not as a diagnostic or crisis-detection tool.

---

## 1. Introduction

### 1.1 Background

Mental-health problems are common among young adults, and many first express distress in text: social-media posts, journal entries, chat messages to a campus counseling service. Reading such text carefully takes trained people, and their time is limited. Text classification with deep learning can help sort or flag messages so that human attention goes where it is most needed, provided the system's limits are understood.

### 1.2 Real-world problem

Who has the problem? Campus counseling units and peer-support teams that receive more written messages than staff can read promptly, and individuals who want a private way to reflect on how they are writing about their feelings.

What is the problem? Messages describing anxiety, depression or suicidal thoughts are mixed with everyday messages. Without a first-pass sort, an urgent message can wait in a queue behind routine ones.

Why deep learning? Distress is expressed in varied, indirect language ("I just want everything to stop"). Keyword rules miss paraphrases and misfire on negations. A pretrained Transformer encoder models words in context, which is what this task needs.

How does the system help? MindCare classifies a message into four text categories and shows the class probabilities. A low-confidence result is withheld rather than shown as a label, and any explicit crisis wording triggers support resources through a separate rule, independent of the model.

### 1.3 Target users and stakeholders

- **Primary:** students using MindCare as a private self-reflection tool (text is processed on their own device).
- **Secondary:** counseling or peer-support staff, as a research prototype for message triage.
- **Indirect:** the people who wrote the training posts, whose data must be handled responsibly.

### 1.4 Usage scenario

A student opens the MindCare website, types how they feel in English and receives (a) the predicted text category with probabilities on the Analysis page, or (b) a controlled supportive reply in the chat, with help-line information whenever crisis wording or a confident Suicidal prediction appears.

### 1.5 Problem statement

Can a compact pretrained Transformer, fine-tuned on public social-media text, classify English mental-health-related messages into four categories accurately enough, and cheaply enough to run on a user's device, to be useful as a self-reflection and triage-support prototype?

### 1.6 Objectives

1. Prepare a clean, leakage-controlled dataset with documented provenance.
2. Fine-tune a pretrained Transformer and compare it against a baseline under several training scenarios.
3. Analyse training behaviour, errors and computational cost.
4. Deliver a working application that runs the trained model on user input.
5. Evaluate real-world suitability and limitations honestly.

### 1.7 Related work

Transformer encoders are the standard approach for mental-health text classification: Murarka et al. [10] fine-tuned RoBERTa to classify Reddit posts into several mental-illness categories, one of the collections behind this project's dataset. However, reviews of this field warn that labels derived from subreddits are noisy proxies for mental state [12], and Harrigian et al. [11] showed that such models lose much of their accuracy when tested on data from a different platform or collection. Shortcut learning [13], where a model relies on superficial cues instead of the intended signal, is a known risk. This project uses a compact BERT [1], [2] so that it can run on the user's device, and tests the generalization concerns above directly (Section 7).

### 1.8 Scope

In scope: English text, four source-defined categories, on-device inference, controlled (template) responses. Out of scope: clinical diagnosis, Indonesian-language classification, generative chat, guaranteed crisis detection.

---

## 2. Dataset and Data Preparation

### 2.1 Source

Mental Health Text Classification Dataset (4-class) by P. Mukherjee, published on Hugging Face as `ourafla/Mental-Health_Text-Classification_Dataset` [7], pinned to revision `e47ef4f6`. The publisher declares a CC BY 4.0 license. The dataset aggregates three public collections: Suicide and Depression Detection [8], Sentiment Analysis for Mental Health [9] and the mental-illness detection data of Murarka et al. [10] Texts are social-media posts, largely from Reddit.

### 2.2 Characteristics

| Property | Value |
|---|---|
| Language | English |
| Input | free-text post (1 to several hundred words) |
| Target | one of Anxiety, Depression, Normal, Suicidal |
| Source rows | 49,612 train file, 992 test file |
| Label nature | assigned by source (mostly subreddit of origin), not clinical diagnosis |

The dataset card reports 48,945 training rows, but the pinned file actually contains 49,612; the report uses the observed count.

### 2.3 Data distribution

| Split | Anxiety | Depression | Normal | Suicidal | Total |
|---|---:|---:|---:|---:|---:|
| Train | 4,523 | 12,118 | 15,207 | 9,308 | 41,156 |
| Validation | 798 | 2,138 | 2,684 | 1,643 | 7,263 |
| Test | 248 | 248 | 248 | 248 | 992 |

Training data is imbalanced (Normal is 3.4 times Anxiety), while the published test set is balanced. This difference matters for interpreting results (Section 7).

### 2.4 Data quality

- 13 texts appeared with conflicting labels and were removed from all splits.
- 1,193 training rows were removed as normalized exact duplicates, conflicts or overlaps with the test set.
- No empty rows were found.
- 44% of test texts (438 of 992) exceed 128 tokens and are truncated by the model.
- Texts contain slang, profanity, typos and URLs, typical of Reddit.

### 2.5 Preprocessing

1. Download pinned CSV files and verify SHA-256 checksums.
2. Normalize text for duplicate detection (Unicode NFKC, case-folding, whitespace collapse). The model itself receives the original text.
3. Remove conflicting labels and exact duplicates, including any training text that also appears in the test set.
4. Tokenize with the BERT WordPiece tokenizer (lower-case vocabulary, 30,522 tokens), truncating at 128 tokens; dynamic padding per batch.

No augmentation was applied: paraphrasing mental-health text automatically risks changing its meaning.

### 2.6 Train/validation/test split

The source test file is kept untouched as the final test set. A stratified 15% of the remaining training pool (seed 42) becomes the validation set. Checkpoint and experiment selection use validation macro-F1 only; the test set is evaluated once after selection.

### 2.7 Data limitations and potential bias

- Labels come from where a post was written (e.g. a depression subreddit), not from a clinician. "Normal" posts come from unrelated communities, so the model may partly learn topic and style rather than mental state.
- No author IDs exist, so posts by the same author can fall into both training and test sets; near-duplicates are not removed.
- Reddit users skew young, Western and English-speaking; performance on other groups, on Indonesian text or on private chat is unknown.
- Consent for the original posts was not independently audited beyond the publisher's license. Raw posts are not republished in the repository or website.

---

## 3. Deep Learning Fundamentals and Model

### 3.1 Relevant concepts

**Transformer encoder** [3]. Each token is embedded and then refined by layers of multi-head self-attention, in which every token attends to every other token, followed by a position-wise feed-forward network. Residual connections and layer normalization stabilize training. Unlike an RNN, the whole sequence is processed in parallel and long-range context is captured directly.

**Transfer learning.** A model pretrained on a large corpus already encodes general language knowledge. Fine-tuning adapts all of its weights to a smaller labelled task with a few epochs at a low learning rate.

### 3.2 Selected architecture

Google BERT `bert_uncased_L-2_H-128_A-2` ("BERT-Tiny") [2], revision `30b0a37c`, Apache 2.0.

| Component | Setting |
|---|---|
| Embeddings | WordPiece (30,522) + position (512) + segment, size 128 |
| Encoder | 2 Transformer layers, 2 attention heads, feed-forward size 512, GELU |
| Dropout | 0.1 (hidden and attention) |
| Classification head | [CLS] pooled output → dropout → linear 128 → 4 |
| Output | softmax probabilities over 4 classes |
| Parameters | 4,386,436 (all trainable) |

**Pretraining.** The standard BERT objectives, masked language modelling (predict 15% masked tokens) and next-sentence prediction, on BookCorpus and English Wikipedia [1]. Turc et al. [2] showed that pretraining such compact models directly, rather than training them from scratch on the task, gives clearly better downstream results.

**Why this model.** (1) It is pretrained, so it already understands English context, unlike an LSTM trained from scratch. (2) It is small enough to train on a CPU in minutes and to run in a browser (≈18 MB ONNX), which keeps user text on the device, an important privacy property for mental-health input. (3) Larger encoders (BERT-base, 110 M parameters) would likely score higher but are 25 times larger, too heavy for on-device use.

**Limitations of the pretrained model.** Its pretraining text (books, Wikipedia) differs from Reddit language; its 2-layer depth limits how much nuance it can represent; its vocabulary is lower-case English, so Indonesian text is split into meaningless pieces.

### 3.3 Loss function, optimizer and training strategy

- **Loss:** cross-entropy over the 4 classes.
- **Optimizer:** AdamW (decoupled weight decay) [4], learning rate 5 × 10⁻⁵ in the main configuration.
- **Batch size:** 32. **Epochs:** 4. **Max length:** 128 tokens. **Seed:** 42.
- **Strategy:** full fine-tuning of all layers. After each epoch, the model is evaluated on the validation set and the epoch with the highest validation macro-F1 is kept.
- **Why these values:** 2–5 × 10⁻⁵ and 2–4 epochs are the ranges recommended by Devlin et al. [1] for BERT fine-tuning; 128 tokens covers the majority of posts while keeping CPU training feasible.

Macro-F1 is used for selection because it weights all four classes equally; plain accuracy would reward the model for doing well on the dominant Normal class.

---

## 4. System Design and Implementation

### 4.1 System architecture

```
User text (browser)
   │
   ├─► Safety rule (crisis wording, EN + ID) ──► support resources
   │
   ├─► Tokenizer (Transformers.js, WordPiece, max 128)
   │      │
   │      ▼
   │   BERT-Tiny ONNX model (ONNX Runtime Web / WebAssembly)
   │      │
   │      ▼
   │   Softmax probabilities ──► threshold 0.55 ──► label or "uncertain"
   │
   └─► Conversation router (greeting / out-of-scope / category template)
          │
          ▼
       Displayed result: label + probabilities, or controlled reply
```

### 4.2 Application workflow

1. **Input:** the user types a message on `/analysis` or in the chat.
2. **Preprocessing:** WordPiece tokenization identical to training (same tokenizer files).
3. **Inference:** the exported ONNX model runs in the browser.
4. **Prediction:** softmax over four classes; if the top probability is below 0.55 the result is shown as uncertain.
5. **Output:** `/analysis` shows the label and all class probabilities; the chat shows a template reply and labels it as rule-based. `/research` shows the test metrics, confusion matrix and training curves of the deployed checkpoint.

### 4.3 Model integration

The PyTorch checkpoint is exported to ONNX and compared with PyTorch on test inputs (maximum absolute logit difference 1.2 × 10⁻⁶). The website records the checkpoint's SHA-256 hash so the displayed metrics always belong to the deployed weights. An optional FastAPI backend serves the same checkpoint for local experiments (`/api/analyze`, `/api/chat`).

### 4.4 Development framework and environment

| Layer | Tools |
|---|---|
| Training | Python 3.12–3.13, PyTorch 2.6 [6], Hugging Face Transformers 4.57.1 [5], scikit-learn |
| Export | ONNX, ONNX Runtime [14] |
| Web app | Next.js (React, TypeScript, Tailwind), Transformers.js, ONNX Runtime Web |
| Optional API | FastAPI, Uvicorn |
| Hardware | CPU only, 2 threads (no GPU) |
| Quality | GitHub Actions CI, Python unittest (27 tests), Node test scripts |

### 4.5 Implementation details

- `scripts/prepare_dataset.py`: download, checksum, deduplicate, split.
- `scripts/train_transformer.py`: fine-tuning with validation-based checkpoint selection; refuses to overwrite earlier runs.
- `scripts/analyze_model.py`: error analysis and cost measurements.
- `scripts/export_browser_model.py`: ONNX export with parity check.
- `frontend/lib/safety.ts` + `safety-patterns.json`: crisis rule shared with the Python API, run before any model output.

---

## 5. Experimental Methodology

### 5.1 Research questions

- **RQ1:** How much does the amount of training data affect performance?
- **RQ2:** How sensitive is fine-tuning to the learning rate?
- **RQ3:** What is the trade-off between input length (context) and speed/accuracy?
- **RQ4:** Does a pretrained Transformer outperform a classical text classifier and a recurrent network trained from scratch on the same data?

### 5.2 Baseline and scenarios

All runs use the same pretrained model, seed (42), validation and test sets, optimizer (AdamW), batch size (32) and 4 epochs. One variable changes per experiment.

| ID | Experiment | Variable changed | Value | Why |
|---|---|---|---|---|
| B | Baseline | training size | 2,000 per class (8,000) | small-data reference |
| E1 | Full data | training size | all 41,156 | RQ1 |
| E2 | Lower LR | learning rate | 2 × 10⁻⁵ (vs 5 × 10⁻⁵) | RQ2 |
| E3 | Higher LR | learning rate | 1 × 10⁻⁴ | RQ2 |
| E4 | Shorter input | max length | 64 tokens (vs 128) | RQ3 |

E2–E4 use the full training data, so they are compared with E1.

Comparison models (`scripts/train_baselines.py`), trained and evaluated on the identical splits with the same selection rule:

| ID | Model | Setup |
|---|---|---|
| C1 | TF-IDF + Logistic Regression | word 1–2-gram TF-IDF (min_df 2, 200k features, sublinear tf); C chosen from {0.5, 1, 2, 4, 8} on validation (selected C = 4) |
| C2 | Bi-LSTM (no pretraining) | own vocabulary (30k words), embedding 128, bidirectional LSTM 128, dropout 0.3, Adam 1e-3, batch 64, 6 epochs, max 128 words; best epoch 3 |

### 5.3 Evaluation metrics

- **Macro-F1** (primary): equal weight per class, robust to the training imbalance.
- **Accuracy**, **per-class precision/recall/F1** and **confusion matrix**.
- **Recall of Suicidal** receives special attention: a missed Suicidal text is the most harmful error for this use.
- **Cost:** training time, parameters, model size, inference latency, memory.

### 5.4 Procedure

1. Prepare data once (fixed hashes shared by all runs).
2. Train each configuration; evaluate on validation after every epoch; keep the best epoch by validation macro-F1.
3. Evaluate the kept checkpoint once on the test set.
4. Select the final model by validation macro-F1 only.
5. Run error analysis and cost measurement on the selected model.

---

## 6. Results

All numbers below come from executed runs stored in `research/results/` and `research/analysis/`. Validation metrics are taken at the selected epoch.

### 6.1 Training and validation results

| Run | Train size | LR | Max len | Selected epoch | Val loss (best) | Val accuracy | **Val macro-F1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 8,000 | 5e-5 | 128 | 3 | 0.634 | 0.734 | 0.713 |
| E1 | 41,156 | 5e-5 | 128 | 4 | 0.481 | 0.807 | 0.792 |
| E2 | 41,156 | 2e-5 | 128 | 4 | 0.523 | 0.782 | 0.767 |
| **E3** | 41,156 | **1e-4** | 128 | **3** | **0.468** | **0.811** | **0.798** |
| E4 | 41,156 | 5e-5 | 64 | 4 | 0.529 | 0.785 | 0.766 |

E3 has the highest validation macro-F1 and is therefore the selected model, chosen before looking at test results.

### 6.2 Training curves

![Training and validation curves for every run](figures/training_curves.png)

*Figure 1. Training/validation loss (left) and accuracy/macro-F1 (right) per epoch.*

![Validation macro-F1 per epoch](figures/val_f1_comparison.png)

*Figure 2. Validation macro-F1 per epoch, all runs.*

### 6.3 Test results

| Run | Test accuracy | **Test macro-F1** | Suicidal precision | Suicidal recall |
|---|---:|---:|---:|---:|
| B | 0.597 | 0.586 | 0.614 | 0.500 |
| E1 | 0.737 | 0.738 | 0.848 | 0.609 |
| E2 | 0.670 | 0.671 | 0.697 | 0.528 |
| **E3 (selected)** | **0.745** | **0.744** | 0.813 | **0.718** |
| E4 | 0.695 | 0.696 | 0.854 | 0.589 |

Per-class test results of the selected model (E3):

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Anxiety | 0.735 | 0.815 | 0.772 | 248 |
| Depression | 0.658 | 0.629 | 0.643 | 248 |
| Normal | 0.778 | 0.819 | 0.798 | 248 |
| Suicidal | 0.813 | 0.718 | 0.762 | 248 |
| **Macro average** | 0.746 | 0.745 | **0.744** | 992 |

![Confusion matrices of the selected model](figures/confusion_matrix.png)

*Figure 3. Confusion matrices of E3 on validation (left) and test (right); each cell shows count and row percentage.*

### 6.4 Comparison with other model types

| Model | Val macro-F1 | Test macro-F1 | Test accuracy | Suicidal recall | Parameters | Size | Latency, 1 message | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 TF-IDF + LR | 0.774 | 0.696 | 0.693 | 0.54 | 0.8 M | 14.5 MB | 0.32 ms | 1.5 min |
| C2 Bi-LSTM | 0.755 | 0.661 | 0.655 | 0.58 | 3.1 M | 12.5 MB | 0.53 ms | 22.6 min |
| **E3 BERT-Tiny** | **0.798** | **0.744** | **0.745** | **0.72** | 4.4 M | 17.6 MB | 0.85 ms | 9.2 min |

Latency was measured for all three models in one process on the same machine (`scripts/benchmark_latency.py`, median of 300 runs, 2 CPU threads); figures: `scripts/make_figures.py`.

Per-class test F1 (Anxiety / Depression / Normal / Suicidal): TF-IDF 0.775 / 0.589 / 0.798 / 0.620; Bi-LSTM 0.705 / 0.560 / 0.733 / 0.647; BERT-Tiny 0.772 / 0.643 / 0.798 / 0.762.

### 6.5 Model variants: computational performance

Training times were measured on the same machine (2 CPU threads, no GPU). The E1 time comes from a rerun with identical settings, which reproduced the original E1 metrics exactly (validation macro-F1 0.792445, test macro-F1 0.737776). B was only run on the earlier machine (2.9 min there; the original E1 took 11.6 min on that machine). Inference was measured in PyTorch on the same CPU: latency for one short message (median of 200 runs) and throughput for the full 992-text test set in batches of 64.

| Run | Test macro-F1 | Training time | Latency, 1 message | Throughput (texts/s) | Parameters | Weights |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 0.738 | 9.3 min | 0.82 ms | ≈950 | 4.39 M | 17.6 MB |
| E2 | 0.671 | 9.2 min | 0.81 ms | ≈1,040 | 4.39 M | 17.6 MB |
| **E3** | **0.744** | 9.2 min | 0.79 ms | ≈1,020 | 4.39 M | 17.6 MB |
| E4 | 0.696 | **5.3 min** | 0.79 ms | **≈1,790** | 4.39 M | 17.6 MB |

Latencies in this table come from separate runs and vary with machine load (re-measuring E3 later gave between 0.85 and 1.21 ms); all variants stay near or below 1 ms. Section 6.4 compares model types in a single run. Loading the model added roughly 150–200 MB to the Python process memory. The browser version downloads a 17.6 MB ONNX file once; afterwards inference runs locally. Browser latency on the user's device was not measured and will be slower than the server figures above, especially on phones.

---

## 7. Analysis and Discussion

### 7.1 Model behaviour: underfitting, convergence and overfitting

- **B (8k subset)** improves quickly until epoch 3 and then flattens. Its validation macro-F1 (0.713) is far below the full-data runs, so this run is limited by data, not by training time.
- **E2 (LR 2 × 10⁻⁵)** is still improving at epoch 4 and its training and validation losses are almost equal (0.520 vs 0.523). This is **underfitting**: the small steps did not reach a good solution in four epochs.
- **E1 (LR 5 × 10⁻⁵)** converges smoothly. Validation loss reaches its minimum at epoch 3 (0.481) and rises slightly at epoch 4 (0.487) while training loss keeps falling: the start of **overfitting**. Macro-F1 still rose slightly at epoch 4, so the best-F1 epoch and the best-loss epoch differ.
- **E3 (LR 1 × 10⁻⁴)** learns fastest (best epoch-1 macro-F1 of all runs, 0.771) and peaks at epoch 3. At epoch 4 training loss drops to 0.346 while validation loss rises to 0.488 and macro-F1 falls: **clear overfitting**. Selecting the epoch by validation macro-F1 avoided using the overfitted weights.
- No run showed unstable training (no loss spikes or divergence). Gradient problems are not expected with only two layers and AdamW.

Training loss is higher than validation loss in the first epochs because training loss is averaged over the whole epoch, including the early steps when the model is still poor, and dropout is active only during training.

### 7.2 Effect of training scenarios

| Change | Effect on test macro-F1 | Interpretation |
|---|---:|---|
| 8k → 41k texts (B → E1) | +0.152 | More data is the biggest single improvement. |
| LR 5e-5 → 2e-5 (E1 → E2) | −0.067 | Too slow for 4 epochs; underfits. |
| LR 5e-5 → 1e-4 (E1 → E3) | +0.006 | Faster convergence; best result, but overfits after epoch 3. |
| 128 → 64 tokens (E1 → E4) | −0.042 | Loses context; 43% less training time and ≈1.8× throughput. |

The model is **sensitive to the learning rate**: halving it from the recommended value cost more than doubling it. The small tiny-BERT model appears to need larger update steps than the 2–5 × 10⁻⁵ commonly used for BERT-base. Note that each configuration was run with one seed only; the E1/E3 difference on validation (0.005) is small and could partly be seed noise. The large differences (B, E2, E4) are well beyond that.

The E3 gain is not uniform across classes. Compared with E1, Suicidal recall rose from 0.61 to 0.72 (misreads of Suicidal as Depression fell from 63 to 36), while Depression recall fell from 0.73 to 0.63, with more Depression texts predicted as Suicidal (18 → 29). For the intended use this is the preferred trade-off: wrongly offering support for a depressed message is less harmful than missing a suicidal one.

### 7.3 Why the model types differ

- **TF-IDF + LR** sees only which words and word pairs occur. Where keywords are decisive it is competitive (Anxiety F1 0.775 vs 0.772 for BERT-Tiny), but it cannot model negation, implied intent or long-range context, and its keywords are tied to the training collection.
- **Bi-LSTM** reads word order but must learn language from 41k texts alone; words outside its vocabulary become unknown, and validation F1 peaked at epoch 3 and then declined.
- **BERT-Tiny** starts with language knowledge from pretraining and WordPiece covers rare words. The largest gain is on Suicidal (F1 0.762 vs 0.620 and 0.647), where intent is often implied.
- **Generalization:** from validation to the differently sourced test set, TF-IDF loses 0.079, Bi-LSTM 0.094 and BERT-Tiny 0.054 macro-F1. The pretrained model is the most robust to the domain shift described in 7.4. TF-IDF is the fastest (0.32 ms), but all three run well under 1 ms, so speed does not change the choice.

### 7.4 Error patterns

The 992 test predictions of E3 were analysed by confusion pair, text length and confidence; a sample of misclassified texts was read manually. Examples are paraphrased here, because the posts are personal.

| True → Predicted | Count | Observed pattern | Example (paraphrased) |
|---|---:|---|---|
| Depression → Anxiety | 40 | Depression posts that describe worry, memory problems or physical symptoms | someone describing brain fog and fear after a job interview |
| Suicidal → Depression | 36 | Long hopeless posts where intent is implied or appears late in the text | months of job loss, debt and loneliness, titled "giving up" |
| Anxiety → Depression | 30 | Anxiety posts that mention sadness, tiredness or low mood | — |
| Depression → Suicidal | 29 | Depression posts with intrusive or passive death-related thoughts | a person repeatedly thinking "kill yourself" but stating no intent |
| Suicidal / Depression → Normal | 23 / 23 | Very short or vague texts with little emotional vocabulary | a one-line post such as "F everything" |
| Normal → Anxiety / Depression | 22 / 15 | Long "Normal" posts that discuss stress, school or family | a teenager describing awkwardness in social situations |

Four patterns stand out:

1. **Overlapping categories.** Most errors are between the three distress classes. Depression and suicidal ideation, and depression and anxiety, co-occur in real life; the source labels come from the community a post was written in, not from its content. Several "errors" read as plausibly correct predictions of a noisy label (e.g. a post labelled Normal that says the writer wants to give up on life).

2. **Length shortcut in the Normal class.** Normal texts in the training data are short (average 23 words, against 106–124 for the other classes), while Normal texts in the test set average 61 words. The model has partly learned "short means Normal" [13]:

   | Normal texts by length | Validation recall | Test recall |
   |---|---:|---:|
   | ≤ 20 words | 0.98 (n=1,978) | 0.95 (n=85) |
   | 21–60 words | 0.91 (n=485) | 0.86 (n=107) |
   | > 60 words | 0.70 (n=221) | 0.54 (n=56) |

   The same shortcut works in reverse: very short distress posts are read as Normal, and several of the most confident errors (confidence above 0.96) are short Suicidal or Depression texts predicted as Normal.

3. **Truncation.** 44% of test texts exceed 128 tokens. Accuracy is 0.91 for texts of ≤32 tokens but 0.72 for truncated texts. In some Suicidal posts the explicit statement comes after the cut-off. E4 confirms this: with 64 tokens, 70% of test texts are truncated and accuracy on them falls to 0.64.

4. **Domain shift between validation and test.** Validation accuracy (0.811) is 6.6 points above test accuracy (0.745). The test file comes from a different collection: its Anxiety and Depression posts are entirely lower-case and longer, half of its Suicidal posts have the title fused to the body, and its Normal posts are longer. (Casing alone does not affect this uncased model, but length and source style do.) This matches the finding of Harrigian et al. [11] that mental-health classifiers lose accuracy across collections. The test score is the more realistic estimate.

### 7.5 Confidence and abstention

Correct predictions have a mean confidence of 0.85, wrong ones 0.67, so confidence carries useful information. With the 0.55 threshold the app withholds a label for 116 of 992 test texts (11.7%); 68 of those (59%) would have been wrong, and accuracy on the remaining texts rises from 0.745 to 0.789. However, the threshold was chosen by hand, the probabilities are not calibrated, and some errors are made with confidence above 0.95. Abstention reduces errors but cannot be relied on to catch them.

### 7.6 Strengths

- Clear gain from pretrained, fully fine-tuned BERT; reproducible to the last digit with a fixed seed.
- Strong precision on Suicidal (0.81) and Normal recall of short everyday texts (0.95+).
- Very low cost: under 1 ms per message on a CPU, 17.6 MB, runs privately in the browser.

### 7.7 Weaknesses

- Depression is the weakest class (F1 0.64), confused with both neighbours.
- 28% of Suicidal test texts are not recognised as Suicidal.
- Shortcut learning on text length, and a 6.6-point drop from validation to test.

### 7.8 Trade-offs

E3 is both the most accurate model and no more expensive than E1, so there is no accuracy/cost conflict among the 128-token runs. E4 is the efficiency option: compared with E1 it trains 43% faster with ≈1.9× throughput, at the cost of 0.042 test macro-F1 (and Suicidal recall 0.59 instead of 0.61). Since inference is already below 1 ms, that speed gain is not worth the loss here. A larger encoder (e.g. BERT-base) would likely be more accurate but at 25× the size would no longer suit on-device use.

### 7.9 Robustness

Robustness was examined through the change of collection (validation → test: −0.066 accuracy), text length (accuracy 0.91 → 0.72 from short to truncated texts) and the source-style differences described above. Robustness to other platforms, to private chat language and to Indonesian was not tested and is expected to be worse; the Indonesian case in particular is outside the tokenizer's vocabulary.

### 7.10 Limitations

- Single seed per configuration; no confidence intervals.
- Labels are community-based proxies, not clinical assessments; some test labels appear wrong on reading.
- No author-level separation between splits; near-duplicates not removed.
- Only four epochs and three hyperparameters were explored; class weighting, longer inputs and other architectures were not tested.

---

## 8. Real-World Evaluation

### 8.1 Stakeholders and evaluation scenario

The intended setting is a student typing a short English reflection on their own device, and (as a research prototype) staff exploring triage support. The practical evaluation therefore asks three questions: is the output understandable and useful, does the safety behaviour reach people who need it, and can it run where it is needed?

### 8.2 Safety behaviour on the test set

In the app, support resources appear when the independent crisis rule fires **or** the model predicts Suicidal with confidence ≥ 0.55. Applying both to the 992 test texts (`frontend/scripts/safety-coverage.cjs`):

| True label | Crisis rule | Confident Suicidal prediction | Either (resources shown) |
|---|---:|---:|---:|
| Suicidal (n=248) | 143 (57.7%) | 168 (67.7%) | **204 (82.3%)** |
| Depression (n=248) | 57 | 22 | 67 (27.0%) |
| Anxiety (n=248) | 9 | 3 | 12 (4.8%) |
| Normal (n=248) | 4 | 5 | 9 (3.6%) |

The two mechanisms complement each other: together they reach 82% of Suicidal texts, more than either alone. Still, **44 of 248 Suicidal texts (17.7%) would receive no support resources.** MindCare must therefore never be presented as a crisis detector; this is stated in the interface and must remain so. Showing resources to 27% of Depression texts is acceptable, since over-offering help is far less harmful than missing someone.

### 8.3 User testing

_[To be completed with real participants. Do not fill this in without actually running the sessions.]_

Planned protocol (≈5–8 students, 15 minutes each):

1. Short briefing: academic prototype, not a diagnosis, participants may write invented or neutral messages instead of personal ones.
2. Tasks: (a) write one everyday message and one stressed message on `/analysis` and explain the result in their own words; (b) have a 3-turn chat; (c) find the support resources; (d) open `/research` and say what the confusion matrix shows.
3. Measures: task success, System Usability Scale (10 items), and three open questions — Was the result understandable? Would you use this, and when? What felt wrong or unsafe?
4. Report: number of participants, task success rate, mean SUS score, main feedback themes, and changes made in response.

| Participant | Task success (a–d) | SUS score | Main feedback |
|---|---|---:|---|
| P1 | | | |
| … | | | |

### 8.4 Usefulness

For self-reflection, the probabilities give a quick, private signal of how a text reads, and the abstention avoids forcing a label onto ambiguous messages. For triage research, a 74% macro-F1 with 72% Suicidal recall is useful for exploring the idea but **not** sufficient to prioritise real messages without human reading.

### 8.5 Computational cost and deployment considerations

- **Hardware:** trains in about 9 minutes on 2 CPU threads; no GPU required. Inference is under 1 ms per message on a server CPU.
- **Model size:** 17.6 MB, downloaded once by the browser; text never leaves the device, which suits sensitive input.
- **Scalability:** because inference runs on each user's device, server load does not grow with users; the PyTorch model processes ≈1,000 texts per second on 2 CPU threads, so the optional FastAPI backend could serve a campus-scale service.
- **Practical suitability:** the academically best model (E3) is also the most suitable one to deploy here; the efficiency gain of E4 is not needed.

### 8.6 Practical limitations

- English only; Indonesian users (the most likely local users) are not served by the classifier.
- Trained on public Reddit posts; private chat messages may look different.
- Not clinically validated; categories are not diagnoses.
- The 0.55 threshold and the crisis keywords are heuristics; 17.7% of Suicidal test texts received no resources.
- Model performance should be re-evaluated before any real-world use, ideally on data from the target population with ethical approval.

---

## 9. Conclusion

**Main findings.** A compact pretrained BERT (4.4 M parameters), fully fine-tuned on 41,156 public posts, classifies English mental-health-related text into four categories with a test macro-F1 of 0.744 and accuracy of 0.745, running in under 1 ms per message and entirely in the browser.

**Best-performing approach.** E3 (learning rate 1 × 10⁻⁴, epoch 3), selected by validation macro-F1. It also gave the highest Suicidal recall (0.72).

**Comparison with other models.** BERT-Tiny outperformed TF-IDF + Logistic Regression (0.696) and a Bi-LSTM trained from scratch (0.661) on the same test set, mainly because pretraining gives it context understanding that transfers to differently sourced text.

**Experimental findings.** Training data size had the largest effect (+0.15 macro-F1). The model is sensitive to the learning rate: 2 × 10⁻⁵ underfits within four epochs, while 1 × 10⁻⁴ converges fastest and overfits after epoch 3. Shorter inputs (64 tokens) halve training time but lose 0.05 macro-F1.

**Real-world suitability.** Suitable as an academic prototype for private self-reflection and for exploring triage; not suitable for diagnosis or as a crisis detector, since 18% of Suicidal test texts received no support resources even with the crisis rule.

**Limitations.** Noisy community-based labels, a length shortcut in the Normal class, a 6.6-point accuracy drop between collections, single-seed experiments, English only.

**Future improvements.**
1. Balance text length across classes during training (or add long everyday texts) to remove the length shortcut.
2. Try class-weighted loss or threshold tuning for higher Suicidal recall.
3. Use longer inputs (256 tokens or head+tail truncation) so that late statements are not cut off.
4. Repeat experiments with several seeds and report confidence intervals.
5. Fine-tune a multilingual model on Indonesian data collected with consent, and validate with counselling professionals.
6. Calibrate probabilities (e.g. temperature scaling) before relying on the threshold.

---

## 10. AI Usage Declaration

AI tools were used during development as permitted by the course (AI Use Type: Integrated). All experimental results in this report come from training and evaluation runs that were actually executed; their output files are in the repository and were checked against every number in the report.

### 10.1 AI Usage Log

| AI tool | Purpose | Project component | How the output was verified |
|---|---|---|---|
| Claude (Anthropic) | Compare the project against the assignment brief and list missing requirements | Planning | Checked each item against the brief sections 9–24 |
| Claude (Anthropic) | Propose and run experiments E2–E4 with the existing training script; rerun E1 | Experimental workflow | Metrics read from the generated `training_report.json` files; E1 rerun reproduced the original metrics exactly |
| Claude (Anthropic) | Write `scripts/analyze_model.py`, `scripts/plot_experiments.py` and `frontend/scripts/safety-coverage.cjs` | Error analysis, figures, safety evaluation | Analysis script reproduced the stored test accuracy (0.736895) of the original checkpoint before use; figures inspected visually |
| Claude (Anthropic) | Found and fixed a bug where every training run overwrote `research/results/transformer.json` | Training pipeline | Restored the file from Git; each run now writes its own file |
| Claude (Anthropic) | Switch the deployed model to E3 and re-export to ONNX | Application | ONNX/PyTorch logit difference 1.2 × 10⁻⁶; 27 Python tests, all frontend tests, production build and smoke test passed |
| Claude (Anthropic) | Write `scripts/train_baselines.py` and run the TF-IDF + LR and Bi-LSTM comparison | Comparison models | Same splits and selection rule as the Transformer; numbers read from `research/results/baseline-*.json` |
| Claude (Anthropic) | Draft this technical report | Report | Every number cross-checked against `research/results/` and `research/analysis/`; references checked to exist |
| _[tool used earlier]_ | _[e.g. coding assistant for the Next.js interface]_ | _[component]_ | _[how you checked it]_ |
| _[tool used earlier]_ | _[e.g. debugging the training script]_ | _[component]_ | _[how you checked it]_ |

### 10.2 Errors found in AI-assisted work

- The training script silently overwrote the published result file each time an experiment ran; this was noticed when a published file showed today's date and a different checkpoint hash, and was fixed before any result was used.
- The first version of the analysis script crashed on relative model paths; its output was not used until fixed and re-validated.
- A summary table printed learning rates rounded to four decimals (5 × 10⁻⁵ shown as 0.0001); values in this report were taken from the raw JSON instead.

### 10.3 Reflection

_[Write in your own words: which parts you did yourselves, where AI helped most, one decision you made differently from the AI's suggestion, and what you learned about verifying AI output. This section is assessed on your own understanding.]_

---

## References

[1] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in *Proc. NAACL-HLT*, 2019, pp. 4171–4186.

[2] I. Turc, M.-W. Chang, K. Lee, and K. Toutanova, "Well-read students learn better: On the importance of pre-training compact models," arXiv:1908.08962, 2019.

[3] A. Vaswani *et al.*, "Attention is all you need," in *Proc. NeurIPS*, 2017.

[4] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.

[5] T. Wolf *et al.*, "Transformers: State-of-the-art natural language processing," in *Proc. EMNLP: System Demonstrations*, 2020, pp. 38–45.

[6] A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Proc. NeurIPS*, 2019.

[7] P. Mukherjee, "Mental Health Text Classification Dataset (4-class)," Hugging Face, 2025. [Online]. Available: https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset (revision e47ef4f6, CC BY 4.0).

[8] N. Komati, "Suicide and Depression Detection," Kaggle. [Online]. Available: https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch

[9] S. Sarkar, "Sentiment Analysis for Mental Health," Kaggle. [Online]. Available: https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health

[10] A. Murarka, B. Radhakrishnan, and S. Ravichandran, "Classification of mental illnesses on social media using RoBERTa," in *Proc. 12th Int. Workshop on Health Text Mining and Information Analysis (LOUHI)*, 2021, pp. 59–68.

[11] K. Harrigian, C. Aguirre, and M. Dredze, "Do models of mental health based on social media data generalize?" in *Findings of EMNLP*, 2020, pp. 3774–3788.

[12] S. Chancellor and M. De Choudhury, "Methods in predictive techniques for mental health status on social media: A critical review," *npj Digital Medicine*, vol. 3, no. 43, 2020.

[13] R. Geirhos *et al.*, "Shortcut learning in deep neural networks," *Nature Machine Intelligence*, vol. 2, pp. 665–673, 2020.

[14] ONNX Runtime developers, "ONNX Runtime," 2021. [Online]. Available: https://onnxruntime.ai

## Appendix

### A. Team contribution statement

| Member | Contributions |
|---|---|
| Kristian Novan (2802458560) | Project development (model training and web application), final report, presentation slides |
| Justin Lysander (2802418651) | Dataset research and collection, project video production |
| Laurentius Matthew (2802447172) | Dataset research and collection, project video production and editing |
| Bonaventura Gregy Nathaniel Senna (2802448723) | Presentation slides, demo video, project video production and editing |

The use of AI tools in these tasks is declared in Section 10.

Coordination: GitHub repository with pull requests and CI checks.

### B. Reproducing the results

```bash
python -m scripts.prepare_dataset
python -m scripts.download_base_model
python -m scripts.train_transformer --output models/exp-e1-lr5e-5
python -m scripts.train_transformer --learning-rate 2e-5 --output models/exp-lr2e-5
python -m scripts.train_transformer --learning-rate 1e-4 --output models/exp-lr1e-4
python -m scripts.train_transformer --max-length 64 --output models/exp-len64
python -m scripts.train_transformer --max-train-per-class 2000 --output models/subset-baseline
python -m scripts.analyze_model --model models/exp-lr1e-4 --output research/analysis/e3_lr1e-4.json
node frontend/scripts/safety-coverage.cjs research/analysis/e3_lr1e-4.json
```

### C. Screenshots

_[Insert screenshots of the Analysis page, the chat with support resources, and the Research page.]_

### D. Key code: checkpoint selection (from `scripts/train_transformer.py`)

The model is evaluated on validation after every epoch; the weights with the highest validation macro-F1 are kept, and the test set is evaluated only once, after training ends.
