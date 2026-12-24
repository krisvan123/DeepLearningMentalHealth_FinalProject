# MindCare: Transformer-based Mental Health Text Classification for Early Self-Reflection Support

**Course:** COMP6826001 – Deep Learning · **Final Project** · Academic Year 2026/2027 (Odd)

**Team members:** Kristian Novan (2802458560) · Justin Lysander (2802418651) · Laurentius Matthew (2802447172) · Bonaventura Gregy Nathaniel Senna (2802448723)

**Repository:** https://github.com/krisvan123/DeepLearningMentalHealth_FinalProject

---

## Abstract

Many people describe emotional distress in writing long before they talk to a professional, but counseling services cannot read every message they receive. This project builds MindCare, a working web application that classifies an English text into one of four source-defined categories (Anxiety, Depression, Normal, Suicidal) with a compact pretrained Transformer encoder that is fully fine-tuned in PyTorch. The work had two rounds. In the first round, BERT-Tiny (4.4 M parameters) was tuned on 41,156 texts of the Mental Health Text Classification Dataset; its best run reached a test macro-F1 of 0.744. Error analysis then pointed to a length shortcut, cut-off long texts and a training set whose sources differ in proportion from those of the test set. The second round used a larger encoder (MiniLM, 22.7 M parameters), inputs of up to 256 tokens and 18,000 extra Reddit posts. The selected model, chosen by validation macro-F1, reached 0.822 test macro-F1 and 0.822 accuracy, and Suicidal recall rose from 0.72 to 0.83. A 2 × 2 comparison showed that almost all of this gain came from the larger encoder and longer input (+0.069 to +0.078); the extra data changed the overall score little (+0.000 to +0.010) but helped with long everyday posts. On the same data it outperformed TF-IDF + logistic regression (0.710) and a Bi-LSTM trained from scratch (0.701). Probabilities were calibrated on validation data. The model runs in the browser as a 23 MB 8-bit ONNX file with a test macro-F1 of 0.820. The most frequent error is still Suicidal text predicted as Depression, so MindCare is an academic prototype for self-reflection and triage research, not a diagnostic or crisis-detection tool.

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

Transformer encoders are the standard approach for mental-health text classification: Murarka et al. [10] fine-tuned RoBERTa to classify Reddit posts into several mental-illness categories, one of the collections behind this project's dataset. However, reviews of this field warn that labels derived from subreddits are noisy proxies for mental state [12], and Harrigian et al. [11] showed that such models lose much of their accuracy when tested on data from a different platform or collection. Shortcut learning [13], where a model relies on superficial cues instead of the intended signal, is a known risk. This project uses compact encoders of the BERT family [1], [2], [15] so that the model can run on the user's device, and it examines the shortcut and data-source concerns above directly (Section 7).

### 1.8 Scope

In scope: English text, four source-defined categories, on-device inference, controlled (template) responses. Out of scope: clinical diagnosis, Indonesian-language classification, generative chat, guaranteed crisis detection.

---

## 2. Dataset and Data Preparation

### 2.1 Source

Mental Health Text Classification Dataset (4-class) by P. Mukherjee, published on Hugging Face as `ourafla/Mental-Health_Text-Classification_Dataset` [7], pinned to revision `e47ef4f6`. The publisher declares a CC BY 4.0 license. The dataset aggregates three public collections: Suicide and Depression Detection [8], Sentiment Analysis for Mental Health [9] and the mental-illness detection data of Murarka et al. [10] Texts are social-media posts, largely from Reddit.

For the second round, extra posts were drawn directly from collection [8] (r/teenagers, r/depression and r/SuicideWatch), read through a pinned Hugging Face copy (`joshyii/suicide_depression_detection`, revision `7f52ca0c`). That copy declares no license, so the posts are only processed locally for this coursework and are not republished.

### 2.2 Characteristics

| Property | Value |
|---|---|
| Language | English |
| Input | free-text post (1 to several hundred words) |
| Target | one of Anxiety, Depression, Normal, Suicidal |
| Source rows | 49,612 train file, 992 test file; 348,111 labelled posts in the extra collection, of which 18,000 are used |
| Label nature | assigned by source (mostly subreddit of origin), not clinical diagnosis |

The dataset card reports 48,945 training rows, but the pinned file actually contains 49,612; the report uses the observed count.

### 2.3 Data distribution

| Split | Anxiety | Depression | Normal | Suicidal | Total |
|---|---:|---:|---:|---:|---:|
| Train, first version | 4,523 | 12,118 | 15,207 | 9,308 | 41,156 |
| Validation, first version | 798 | 2,138 | 2,684 | 1,643 | 7,263 |
| **Train, final version** | 4,523 | 17,218 | 20,307 | 14,408 | **56,456** |
| **Validation, final version** | 798 | 3,038 | 3,584 | 2,543 | **9,963** |
| Test (same in both) | 248 | 248 | 248 | 248 | 992 |

Training data is imbalanced (Normal is 4.5 times Anxiety in the final version), while the published test set is balanced.

**The sources are mixed differently in each file.** The publisher combined three collections and held out part of them for testing. Comparing every text with collection [8] (`scripts/check_sources.py`) shows how uneven the mixture is:

| Share of texts that come from collection [8] | Train, first version | Test | Train, final version |
|---|---:|---:|---:|
| Normal (r/teenagers) | 12% | 100% | 34% |
| Suicidal (r/SuicideWatch) | 19% | 100% | 48% |

All Normal and Suicidal test texts are Reddit posts from this one collection, but most Normal training texts are short messages from elsewhere. This is why 6,000 new posts per class (Normal, Depression, Suicidal) were added. Anxiety was not extended because the collection has no such label.

### 2.4 Data quality

- 13 texts appeared with conflicting labels and were removed from all splits.
- 1,193 training rows were removed as normalized exact duplicates, conflicts or overlaps with the test set.
- No empty rows were found.
- 44% of test texts (438 of 992) exceed 128 tokens and were truncated in the first round; with 256 tokens this falls to 20%.
- Texts contain slang, profanity, typos and URLs, typical of Reddit.

### 2.5 Preprocessing

1. Download pinned CSV files and verify SHA-256 checksums.
2. Normalize text for duplicate detection (Unicode NFKC, case-folding, whitespace collapse). The model itself receives the original text.
3. Remove conflicting labels and exact duplicates, including any training text that also appears in the test set.
4. Final version only: add 6,000 posts per class from collection [8]. A post is skipped if it already exists in any split, has two labels, or shares twelve consecutive words with a test or validation text.
5. Tokenize with the BERT WordPiece tokenizer (lower-case vocabulary, 30,522 tokens), truncating at 128 tokens (first round) or 256 tokens (second round); dynamic padding per batch.

No augmentation was applied: paraphrasing mental-health text automatically risks changing its meaning.

### 2.6 Train/validation/test split

The source test file is kept untouched as the final test set. A stratified 15% of the remaining training pool (seed 42) becomes the validation set. The extra posts are divided 85/15 between training and validation; none enter the test set. After this step 2 of 992 test texts share a run of twelve words with a training text.

Checkpoint and model selection use validation macro-F1 only. Each run is scored on the test set once, after its training ends. Two limits must be stated openly: the test set was scored for every run, not only for the final model, and the composition of the test file guided the choice of extra data. The final test score is therefore likely slightly optimistic, and a new external test set would be needed for an independent estimate.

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

### 3.2 Selected architectures

| Component | First round: BERT-Tiny [2] | **Final model: MiniLM [15], [16]** |
|---|---|---|
| Checkpoint | `google/bert_uncased_L-2_H-128_A-2` | `sentence-transformers/all-MiniLM-L6-v2` |
| Revision, license | `30b0a37c`, Apache 2.0 | `1110a243`, Apache 2.0 |
| Embeddings | WordPiece (30,522) + position + segment, size 128 | same vocabulary, size 384 |
| Encoder | 2 layers, 2 attention heads, feed-forward 512 | 6 layers, 12 attention heads, feed-forward 1,536 |
| Activation, dropout | GELU, 0.1 | GELU, 0.1 |
| Classification head | [CLS] pooled output → dropout → linear 128 → 4 | [CLS] pooled output → dropout → linear 384 → 4 |
| Parameters (all trainable) | 4,386,436 | 22,714,756 |

Both are BERT Transformer encoders; they differ in size and pretraining.

**Pretraining.** BERT-Tiny was pretrained with masked language modelling and next-sentence prediction [1]; Turc et al. [2] showed that pretraining such compact models directly gives clearly better results than training them from scratch. MiniLM is a distilled model: a small student network learns to imitate the self-attention of a larger teacher [15]. The checkpoint used here was then trained by its publishers on more than one billion sentence pairs so that sentences with similar meaning get similar vectors [16].

**Why MiniLM for the final model.** (1) BERT-Tiny's two layers limit how much nuance it can represent, and Depression and Suicidal texts differ in nuance. (2) MiniLM is about five times larger but still fits a browser: 23 MB after 8-bit conversion. This keeps user text on the device, an important privacy property here. (3) In a pilot on 8,000 training texts (2 epochs, scored on 3,000 validation texts) it reached a macro-F1 of 0.774, against 0.690 for BERT-Tiny and 0.758 for a MiniLM checkpoint without the sentence-pair training (BERT-Tiny with 128 tokens, both MiniLM models with 256). (4) BERT-base (110 M parameters) would be too heavy for on-device use.

**Limitations of the pretrained model.** Its pretraining text differs from emotional Reddit posts, and its vocabulary is lower-case English, so Indonesian text is split into meaningless pieces.

### 3.3 Loss function, optimizer and training strategy

| Setting | First round (E1 base run) | Second round (final model) |
|---|---|---|
| Loss | cross-entropy over 4 classes | same |
| Optimizer | AdamW [4], weight decay 0.01 | same |
| Learning rate | 5 × 10⁻⁵, constant | 5 × 10⁻⁵, 10% warm-up, then linear decay |
| Batch size, epochs | 32, 4 | 32, 3 |
| Max length | 128 tokens | 256 tokens |
| Batches | random | texts of similar length together (less padding) |
| Precision | float32 | bfloat16 autocast for training, float32 for evaluation |
| Seed | 42 | 42 |

All layers are fine-tuned. After each epoch the model is evaluated on validation and the epoch with the highest validation macro-F1 is kept. Learning rates of 2–5 × 10⁻⁵ and 2–4 epochs are the ranges recommended by Devlin et al. [1].

Macro-F1 is used for selection because it weights all four classes equally; plain accuracy would reward the model for doing well on the dominant Normal class.

---

## 4. System Design and Implementation

### 4.1 System architecture

```
User text (browser)
   │
   ├─► Safety rule (crisis wording, EN + ID) ──► support resources
   │
   ├─► Tokenizer (Transformers.js, WordPiece, max 256)
   │      │
   │      ▼
   │   MiniLM 8-bit ONNX model (ONNX Runtime Web / WebAssembly)
   │      │
   │      ▼
   │   Calibrated probabilities (T = 1.33) ──► threshold 0.55 ──► label or "uncertain"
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
4. **Prediction:** logits are divided by the calibration temperature, then softmax over four classes; if the top probability is below 0.55 the result is shown as uncertain.
5. **Output:** `/analysis` shows the label, all class probabilities, a plain-language explanation and, for Suicidal or crisis wording, support contacts; the chat shows a template reply and labels it as rule-based. `/research` shows the test metrics, confusion matrix and training curves of the deployed checkpoint.

### 4.3 Model integration

The PyTorch checkpoint is exported to ONNX and compared with PyTorch on test inputs (maximum absolute logit difference 2.4 × 10⁻⁶). It is then converted to 8-bit weights, which reduces the file from 91 MB to 23 MB. The 8-bit file is only close to the original, so the exact file the website loads was scored on the test set: macro-F1 0.820 against 0.822 for the PyTorch model. The website records the checkpoint's SHA-256 hash so the displayed metrics always belong to the deployed weights. An optional FastAPI backend serves the same checkpoint for local experiments (`/api/analyze`, `/api/chat`).

### 4.4 Development framework and environment

| Layer | Tools |
|---|---|
| Training | Python 3.12–3.13, PyTorch 2.6 [6], Hugging Face Transformers 4.57.1 [5], scikit-learn |
| Export | ONNX, ONNX Runtime [14] |
| Web app | Next.js (React, TypeScript, Tailwind), Transformers.js, ONNX Runtime Web |
| Optional API | FastAPI, Uvicorn |
| Hardware | CPU only, 2 threads (no GPU) |
| Quality | GitHub Actions CI, Python unittest (28 tests), Node test scripts, browser checks at six screen sizes |

### 4.5 Implementation details

- `scripts/prepare_dataset.py`: download, checksum, deduplicate, split.
- `scripts/train_transformer.py`: fine-tuning with validation-based checkpoint selection; refuses to overwrite earlier runs.
- `scripts/analyze_model.py`: error analysis and cost measurements.
- `scripts/export_browser_model.py`: ONNX export with parity check and 8-bit conversion.
- `scripts/calibrate_model.py`, `scripts/evaluate_model.py`, `scripts/check_sources.py`: calibration, scoring of the website file, and source analysis.
- `frontend/lib/demo-scenarios.ts`: ten topics with ready-made user messages for a live demonstration; replies come from the normal pipeline.
- `frontend/lib/safety.ts` + `safety-patterns.json`: crisis rule shared with the Python API, run before any model output.

---

## 5. Experimental Methodology

### 5.1 Research questions

- **RQ1:** How much does the amount of training data affect performance?
- **RQ2:** How sensitive is fine-tuning to the learning rate?
- **RQ3:** What is the trade-off between input length (context) and speed/accuracy?
- **RQ4:** What do a larger encoder with longer input, and training data that matches the test sources better, each contribute?
- **RQ5:** Does a pretrained Transformer outperform a classical text classifier and a recurrent network trained from scratch on the same data?

### 5.2 Baseline and scenarios

**First round.** All runs use BERT-Tiny, seed 42, the same validation and test sets, AdamW, batch size 32 and 4 epochs. One variable changes per experiment.

| ID | Experiment | Variable changed | Value | Why |
|---|---|---|---|---|
| B | Baseline | training size | 2,000 per class (8,000) | small-data reference |
| E1 | Full data | training size | all 41,156 | RQ1 |
| E2 | Lower LR | learning rate | 2 × 10⁻⁵ (vs 5 × 10⁻⁵) | RQ2 |
| E3 | Higher LR | learning rate | 1 × 10⁻⁴ | RQ2 |
| E4 | Shorter input | max length | 64 tokens (vs 128) | RQ3 |

E2–E4 use the full training data, so they are compared with E1.

**Second round.** Two factors are crossed, so that their effects can be separated:

| ID | Encoder and input length | Training data |
|---|---|---|
| E3 (from round 1) | BERT-Tiny, 128 tokens | first version (41,156) |
| E5 | MiniLM, 256 tokens | first version (41,156) |
| E6 | BERT-Tiny, 128 tokens | final version (56,456) |
| **E7** | MiniLM, 256 tokens | final version (56,456) |

E5 and E7 use the settings in Section 3.3. E6 keeps E3's learning rate (1 × 10⁻⁴) and epochs but uses the new warm-up and decay schedule and batching, so E3 and E6 differ slightly in more than the data.

Comparison models (`scripts/train_baselines.py`), trained and evaluated on the same final splits as E7 with the same selection rule:

| ID | Model | Setup |
|---|---|---|
| C1 | TF-IDF + Logistic Regression | word 1–2-gram TF-IDF (min_df 2, 200k features, sublinear tf); C chosen from {0.5, 1, 2, 4, 8} on validation (selected C = 4) |
| C2 | Bi-LSTM (no pretraining) | own vocabulary (30k words), embedding 128, bidirectional LSTM 128, dropout 0.3, Adam 1e-3, batch 64, 6 epochs, max 128 words; best epoch 6 |

### 5.3 Evaluation metrics

- **Macro-F1** (primary): equal weight per class, robust to the training imbalance.
- **Accuracy**, **per-class precision/recall/F1** and **confusion matrix**.
- **Recall of Suicidal** receives special attention: a missed Suicidal text is the most harmful error for this use.
- **Cost:** training time, parameters, model size, inference latency, memory.

### 5.4 Procedure

1. Prepare data once (fixed hashes shared by all runs).
2. Train each configuration; evaluate on validation after every epoch; keep the best epoch by validation macro-F1.
3. Evaluate the kept checkpoint once on the test set.
4. Select the final model by validation macro-F1 only. Because the two data versions have different validation sets, the candidates are also scored on the same final validation set.
5. Calibrate the selected model on validation.
6. Run error analysis and cost measurement on the selected model.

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
| E5 (MiniLM) | 41,156 | 5e-5 | 256 | 3 | 0.389 | 0.851 | 0.843 |
| E6 (BERT-Tiny) | 56,456 | 1e-4 | 128 | 4 | 0.512 | 0.791 | 0.781 |
| **E7 (MiniLM)** | 56,456 | 5e-5 | 256 | 3 | 0.413 | 0.838 | 0.833 |

B and E1–E5 use the first validation set (7,263 texts); E6 and E7 use the final one (9,963 texts), so these columns are not directly comparable between the two groups. All second-round candidates were therefore scored on the same final validation set:

| Same final validation set | E3 | E5 | E6 | **E7** |
|---|---:|---:|---:|---:|
| Macro-F1 | 0.751 | 0.799 | 0.781 | **0.833** |
| Accuracy | 0.768 | 0.804 | 0.791 | **0.838** |

E7 has the highest validation macro-F1 and is the selected model. E7 was selected and deployed on the comparison with E3; E5 and E6 were completed afterwards to explain the improvement.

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
| E3 (best of round 1) | 0.745 | 0.744 | 0.813 | 0.718 |
| E4 | 0.695 | 0.696 | 0.854 | 0.589 |
| E5 | 0.811 | 0.813 | 0.870 | 0.810 |
| E6 | 0.744 | 0.744 | 0.769 | 0.790 |
| **E7 (selected)** | **0.822** | **0.822** | 0.841 | **0.831** |

Per-class test results of the selected model (E7):

| Class | Precision | Recall | F1 | F1 of E3 | Support |
|---|---:|---:|---:|---:|---:|
| Anxiety | 0.899 | 0.786 | 0.839 | 0.772 | 248 |
| Depression | 0.704 | 0.758 | 0.730 | 0.643 | 248 |
| Normal | 0.859 | 0.911 | 0.885 | 0.798 | 248 |
| Suicidal | 0.841 | 0.831 | 0.836 | 0.762 | 248 |
| **Macro average** | 0.826 | 0.822 | **0.822** | 0.744 | 992 |

![Confusion matrices of the selected model](figures/confusion_matrix.png)

*Figure 3. Confusion matrices of E7 on validation (left) and test (right); each cell shows count and row percentage.*

### 6.4 Comparison with other model types

All four models below were trained on the final data version.

| Model | Val macro-F1 | Test macro-F1 | Test accuracy | Suicidal recall | Parameters | Latency, 1 message | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 TF-IDF + LR | 0.768 | 0.710 | 0.708 | 0.64 | 0.8 M | 0.3 ms | 3 min |
| C2 Bi-LSTM | 0.746 | 0.701 | 0.700 | 0.69 | 4.1 M | 0.7 ms | 98 min |
| E6 BERT-Tiny | 0.781 | 0.744 | 0.744 | 0.79 | 4.4 M | 1.1 ms | 15 min |
| **E7 MiniLM** | **0.833** | **0.822** | **0.822** | **0.83** | 22.7 M | 10.3 ms | 127 min |
| E7, 8-bit website file | – | 0.820 | 0.820 | 0.83 | 22.7 M | 1.4 ms | – |

Latency was measured for all models in one process on the same machine (`scripts/benchmark_latency.py`, median of 300 runs, 2 CPU threads). Training times are approximate, because some runs shared the CPU with other jobs; C2 in particular took 23 minutes on the smaller first data version when it ran alone. On the first data version, C1 and C2 scored 0.696 and 0.661 test macro-F1.

Per-class test F1 (Anxiety / Depression / Normal / Suicidal): TF-IDF 0.739 / 0.604 / 0.809 / 0.685; Bi-LSTM 0.700 / 0.599 / 0.808 / 0.698; BERT-Tiny 0.736 / 0.616 / 0.845 / 0.779; MiniLM 0.839 / 0.730 / 0.885 / 0.836.

### 6.5 First-round variants: computational performance

Training times were measured on the same machine (2 CPU threads, no GPU). The E1 time comes from a rerun with identical settings, which reproduced the original E1 metrics exactly (validation macro-F1 0.792445, test macro-F1 0.737776). B was only run on the earlier machine (2.9 min there; the original E1 took 11.6 min on that machine). Inference was measured in PyTorch on the same CPU: latency for one short message (median of 200 runs) and throughput for the full 992-text test set in batches of 64.

| Run | Test macro-F1 | Training time | Latency, 1 message | Throughput (texts/s) | Parameters | Weights |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 0.738 | 9.3 min | 0.82 ms | ≈950 | 4.39 M | 17.6 MB |
| E2 | 0.671 | 9.2 min | 0.81 ms | ≈1,040 | 4.39 M | 17.6 MB |
| **E3** | **0.744** | 9.2 min | 0.79 ms | ≈1,020 | 4.39 M | 17.6 MB |
| E4 | 0.696 | **5.3 min** | 0.79 ms | **≈1,790** | 4.39 M | 17.6 MB |

Latencies in this table come from separate runs and vary with machine load (re-measuring E3 later gave between 0.85 and 1.21 ms); all variants stay near or below 1 ms. Section 6.4 compares model types in a single run. Loading the model added roughly 150–200 MB to the Python process memory. For the deployed model, the browser downloads a 23.1 MB ONNX file once; afterwards inference runs locally. In a desktop Chrome test on the development machine, one message took roughly 10 to 400 ms, depending on length, first use and machine load. Phones were not measured and will be slower.

---

## 7. Analysis and Discussion

### 7.1 First round: underfitting, convergence and overfitting

- **B (8k subset)** improves quickly until epoch 3 and then flattens. Its validation macro-F1 (0.713) is far below the full-data runs, so this run is limited by data, not by training time.
- **E2 (LR 2 × 10⁻⁵)** is still improving at epoch 4 and its training and validation losses are almost equal (0.520 vs 0.523). This is **underfitting**: the small steps did not reach a good solution in four epochs.
- **E1 (LR 5 × 10⁻⁵)** converges smoothly. Validation loss reaches its minimum at epoch 3 (0.481) and rises slightly at epoch 4 (0.487) while training loss keeps falling: the start of **overfitting**. Macro-F1 still rose slightly at epoch 4, so the best-F1 epoch and the best-loss epoch differ.
- **E3 (LR 1 × 10⁻⁴)** learns fastest (best epoch-1 macro-F1 of all runs, 0.771) and peaks at epoch 3. At epoch 4 training loss drops to 0.346 while validation loss rises to 0.488 and macro-F1 falls: **clear overfitting**. Selecting the epoch by validation macro-F1 avoided using the overfitted weights.
- No run showed unstable training (no loss spikes or divergence). Gradient problems are not expected with only two layers and AdamW.

**Second round, E7.** Training loss falls from 0.612 to 0.303 over three epochs. Validation loss is lowest at epoch 2 (0.413) and slightly higher at epoch 3 (0.423), while validation macro-F1 still rises from 0.829 to 0.833. The model is starting to overfit in the sense of becoming too confident, not yet in the sense of making more errors. This is what the calibration in Section 7.5 corrects.

Training loss is higher than validation loss in the first epochs because training loss is averaged over the whole epoch, including the early steps when the model is still poor, and dropout is active only during training.

### 7.2 First round: effect of training scenarios

| Change | Effect on test macro-F1 | Interpretation |
|---|---:|---|
| 8k → 41k texts (B → E1) | +0.152 | More data is the biggest improvement of the first round. |
| LR 5e-5 → 2e-5 (E1 → E2) | −0.067 | Too slow for 4 epochs; underfits. |
| LR 5e-5 → 1e-4 (E1 → E3) | +0.006 | Faster convergence; best result, but overfits after epoch 3. |
| 128 → 64 tokens (E1 → E4) | −0.042 | Loses context; 43% less training time and ≈1.8× throughput. |

The model is **sensitive to the learning rate**: halving it from the recommended value cost more than doubling it. The small tiny-BERT model appears to need larger update steps than the 2–5 × 10⁻⁵ commonly used for BERT-base. Note that each configuration was run with one seed only; the E1/E3 difference on validation (0.005) is small and could partly be seed noise. The large differences (B, E2, E4) are well beyond that.

The E3 gain is not uniform across classes. Compared with E1, Suicidal recall rose from 0.61 to 0.72 (misreads of Suicidal as Depression fell from 63 to 36), while Depression recall fell from 0.73 to 0.63, with more Depression texts predicted as Suicidal (18 → 29). For the intended use this is the preferred trade-off: wrongly offering support for a depressed message is less harmful than missing a suicidal one.

### 7.3 Second round: what made the difference

| Test macro-F1 | First data version | Final data version | Effect of data |
|---|---:|---:|---:|
| BERT-Tiny, 128 tokens | E3: 0.744 | E6: 0.744 | +0.000 |
| MiniLM, 256 tokens | E5: 0.813 | E7: 0.822 | +0.010 |
| **Effect of encoder and length** | +0.069 | +0.078 | |

**The encoder and the longer input explain almost all of the gain.** They add +0.069 on the first data version and +0.078 on the final one. Encoder and input length were changed together, so their separate effects are unknown; in the first round, however, doubling the length from 64 to 128 tokens added only 0.042.

**The extra Reddit posts changed the overall test score very little.** The effect is +0.000 for BERT-Tiny and +0.010 for MiniLM. A paired bootstrap over the test texts (`scripts/bootstrap_test.py`, 2,000 samples) gives a 95% interval of −0.012 to +0.030 for the MiniLM difference, which includes zero, against +0.053 to +0.105 for E7 compared with E3. The expectation behind the extra data, that the source mixture was a main cause of E3's low test score, was therefore not confirmed. The posts did help where they were meant to: recall for Normal texts of more than 60 words is 0.68 for E5 and 0.84 for E7 (0.54 and 0.68 for BERT-Tiny), although this rests on only 56 texts. E7 also scores highest on the final validation set, which is the reason it was kept.

**Why the model types differ.** TF-IDF + LR sees only which words and word pairs occur; it cannot model negation, implied intent or long-range context. The Bi-LSTM reads word order but must learn language from the training texts alone. The Transformers start with language knowledge from pretraining, and MiniLM has more layers to combine evidence from the whole post. The gap is widest on Suicidal (0.836 against 0.685 and 0.698), where intent is often implied. TF-IDF is much faster, but all models answer in well under a tenth of a second, so speed does not change the choice.

### 7.4 Error patterns

**First round (E3).** This analysis motivated the second round. The 992 test predictions of E3 were analysed by confusion pair, text length and confidence; a sample of misclassified texts was read manually. Examples are paraphrased here, because the posts are personal.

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

4. **Different source mixture.** E3's validation accuracy (0.811) is 6.6 points above its test accuracy (0.745). Both files come from the same three collections, but in very different proportions (Section 2.3): in the test file all Normal and Suicidal texts are Reddit posts from one collection, and Normal texts are longer. Harrigian et al. [11] report that mental-health classifiers lose accuracy when the data source changes. Adding Reddit posts did not raise BERT-Tiny's test score, however (Section 7.3), so the mixture alone does not explain the drop.

**Second round (E7).** Largest confusions compared with E3:

| True → Predicted | E3 | E7 |
|---|---:|---:|
| Suicidal → Depression | 36 | 34 |
| Anxiety → Depression | 30 | 33 |
| Depression → Suicidal | 29 | 28 |
| Depression → Normal | 23 | 16 |
| Depression → Anxiety | 40 | 16 |
| Anxiety → Normal | 12 | 15 |

| Normal texts by length (test recall) | E3 | E7 |
|---|---:|---:|
| ≤ 20 words (n=85) | 0.95 | 0.96 |
| 21–60 words (n=107) | 0.86 | 0.91 |
| > 60 words (n=56) | 0.54 | 0.84 |

The length shortcut is much weaker: long Normal posts are now recognised in 84% of cases instead of 54%. Suicidal texts of at most 20 words remain harder (recall 0.75, n=20) than long ones (0.87). What remains is mostly confusion between neighbouring distress classes, above all in and out of Depression, where the labels themselves overlap.

A separate check with 30 everyday chat messages found another kind of error: "Help me please" and "Thanks, what can I do tonight?" were scored as Suicidal with more than 0.55. The app then shows support contacts, which is harmless but unnecessary. The first-round model made one such error on the same list. The conversation rules now recognise polite follow-up questions before the model is asked.

### 7.5 Calibration and abstention

Raw softmax scores of a fine-tuned Transformer are usually too confident [17]. Temperature scaling divides the logits by one number T; this changes the confidence but never the predicted class. T was fitted on one half of the validation set and checked on the other half: T = 1.33, and the expected calibration error fell from 0.054 to 0.022 (validation loss 0.413 to 0.395).

The threshold is now chosen by a rule instead of by hand: the lowest value, in steps of 0.05, at which at least 85% of the answered validation texts are correct. This gives 0.55 (86.3% correct, 93.5% answered), the same value that was used before.

On the test set the app withholds a label for 89 of 992 texts (9.0%); 44 of those would have been wrong. Accuracy on the remaining texts is 0.853 instead of 0.822. Calibration holds for this data only, and some confident errors remain.

### 7.6 Strengths

- Test macro-F1 of 0.822, clearly above both comparison models trained on the same data, with better results than E3 in every class.
- Suicidal recall of 0.83 with precision 0.84.
- Calibrated probabilities and a threshold with a stated rule.
- Runs privately in the browser with a 23 MB download.

### 7.7 Weaknesses

- Depression is still the weakest class (F1 0.73), confused with both neighbours.
- 17% of Suicidal test texts are not recognised as Suicidal, most of them (34) read as Depression.
- Short requests for help can cause a false crisis alarm.

### 7.8 Trade-offs

MiniLM needs about five times as many parameters as BERT-Tiny, a 23 MB instead of 18 MB download, and roughly two hours instead of ten to fifteen minutes of CPU training. In return it gains about 0.08 test macro-F1 and recognises 28 more of the 248 Suicidal texts. For this use that is clearly worth it. Converting to 8 bits costs 0.002 macro-F1 and makes the file four times smaller. In the first round, E4 (64 tokens) trained 43% faster than E1 but lost 0.042 test macro-F1.

### 7.9 Robustness

Robustness was examined through text length, the source mixture and short chat messages, as described above. E7's accuracy differs by only 1.7 points between validation and test, compared with 6.6 points for E3; the final validation set is also closer to the test set in its sources, so the two gaps are not strictly comparable. Robustness to other platforms, to private chat language and to Indonesian was not tested and is expected to be worse; the Indonesian case in particular is outside the tokenizer's vocabulary.

### 7.10 Limitations

- Single seed per configuration; the bootstrap intervals cover the choice of test texts, not training randomness.
- The test set was scored for every run and guided the choice of extra data, so the final score may be slightly optimistic.
- MiniLM and the longer input were changed together; their separate effects were not measured.
- Labels are community-based proxies, not clinical assessments; some test labels appear wrong on reading.
- No author-level separation between splits; near-duplicates not removed.
- Few hyperparameters were explored for MiniLM; class weighting was not tested.

---

## 8. Real-World Evaluation

### 8.1 Stakeholders and evaluation scenario

The intended setting is a student typing a short English reflection on their own device, and (as a research prototype) staff exploring triage support. The practical evaluation therefore asks three questions: is the output understandable and useful, does the safety behaviour reach people who need it, and can it run where it is needed?

### 8.2 Safety behaviour on the test set

In the app, support resources appear when the independent crisis rule fires **or** the model predicts Suicidal with confidence ≥ 0.55. Applying both to the 992 test texts (`frontend/scripts/safety-coverage.cjs`):

| True label | Crisis rule | Confident Suicidal prediction | Either (resources shown) |
|---|---:|---:|---:|
| Suicidal (n=248) | 143 | 196 | **214 (86.3%)** |
| Depression (n=248) | 57 | 19 | 65 (26.2%) |
| Anxiety (n=248) | 9 | 3 | 12 (4.8%) |
| Normal (n=248) | 4 | 5 | 7 (2.8%) |

Together the two mechanisms reach 86.3% of Suicidal texts, more than either alone (E3: 82.3%). Still, **34 of 248 Suicidal texts (13.7%) would receive no support resources.** MindCare must therefore never be presented as a crisis detector; this is stated in the interface and must remain so. Showing resources to 26.2% of Depression texts is acceptable, since over-offering help is far less harmful than missing someone. After crisis wording, later replies in the same conversation now keep repeating the support contacts.

### 8.3 User testing

Six students tried the website. They wrote an everyday message and a stressed message on `/analysis`, exchanged at least three messages in the chat, rated ten statements of the System Usability Scale [18] from 1 (strongly disagree) to 5 (strongly agree), and answered three open questions. All six completed both tasks.

| No. | Statement | Answers | Mean |
|---|---|---|---:|
| 1 | I would like to use this website often | 3 × 5, 3 × 4 | 4.50 |
| 2 | The website is too complicated | 6 × 1 | 1.00 |
| 3 | The website is easy to use | 6 × 5 | 5.00 |
| 4 | I would need help from a technical person | 6 × 5 | 5.00 |
| 5 | The features fit together well | 6 × 5 | 5.00 |
| 6 | There is too much inconsistency | 4 × 2, 2 × 1 | 1.67 |
| 7 | Most people would learn it quickly | 6 × 5 | 5.00 |
| 8 | The website is cumbersome | 6 × 1 | 1.00 |
| 9 | I felt confident using it | 2 × 5, 4 × 4 | 4.33 |
| 10 | I needed to learn a lot first | 6 × 1 | 1.00 |

**The mean SUS score is 85.4 out of 100.** Statement 4 lowers the score: the participants explained that they understood "help" as help from a mental-health professional, not technical help. The score is reported without correction.

| Question | Main answers | Change made afterwards |
|---|---|---|
| Was the result understandable? | Several participants needed an explanation of the label and the percentages | The result page now explains in plain language what the category and the percentages mean and what the user can do next |
| When would you use it? | When they want to understand what they are feeling and why | – |
| Did anything feel wrong or unsafe? | No | Support contacts were still made more visible |

**Limits of this test.** Six participants are few and all are students known to the team. They tried the version before the second round, so the changes above have not been tested with users. Answers were written down by the team from memory after the sessions, individual answer sheets and the messages typed by participants were not kept, and finding the support contacts was not tested.

**Check by the team.** Three invented messages were run through the final website; these are not participants' messages:

| Message | Result |
|---|---|
| I went to the library today and then had lunch with my friends. | Normal, 98.6% |
| I can't stop worrying about my final exam and my heart keeps racing every night. | Anxiety, 96.6% |
| I feel empty lately and I don't enjoy the things I used to love anymore. | Depression, 85.5% |

### 8.4 Usefulness

For self-reflection, the probabilities give a quick, private signal of how a text reads, and the abstention avoids forcing a label onto ambiguous messages. For triage research, a macro-F1 of 0.82 with 83% Suicidal recall is useful for exploring the idea but **not** sufficient to prioritise real messages without human reading.

### 8.5 Computational cost and deployment considerations

- **Hardware:** the final model trained in about 2.1 hours on 2 CPU threads; no GPU was needed. BERT-Tiny needs about 9 to 15 minutes.
- **Model size:** 23.1 MB, downloaded once by the browser; text never leaves the device, which suits sensitive input.
- **Speed:** a short message takes about 1 ms with the 8-bit model on the test machine.
- **Scalability:** because inference runs on each user's device, server load does not grow with users.
- **Devices:** the interface was checked at phone, tablet and laptop sizes, upright and sideways.

### 8.6 Practical limitations

- English only; Indonesian users (the most likely local users) are not served by the classifier.
- Trained on public Reddit posts; private chat messages may look different.
- Not clinically validated; categories are not diagnoses.
- The 0.55 threshold and the crisis keywords are heuristics; 13.7% of Suicidal test texts received no resources.
- Model performance should be re-evaluated before any real-world use, ideally on data from the target population with ethical approval.

---

## 9. Conclusion

**Main findings.** A compact pretrained Transformer (MiniLM, 22.7 M parameters), fully fine-tuned on 56,456 public posts, classifies English mental-health-related text into four categories with a test macro-F1 of 0.822 and accuracy of 0.822. An 8-bit version (0.820 macro-F1) runs entirely in the browser.

**From first to second round.** The best first-round model (BERT-Tiny, E3) reached 0.744. Its error analysis led to a larger encoder, longer input and better matched training data. A 2 × 2 comparison attributes almost all of the gain to the encoder and longer input (+0.069 to +0.078 macro-F1). The extra Reddit data changed the overall score by at most +0.010, which is within the uncertainty of the test set, but improved recall on long everyday posts from 0.68 to 0.84.

**Comparison with other models.** On the same data MiniLM outperformed TF-IDF + logistic regression (0.710), a Bi-LSTM trained from scratch (0.701) and BERT-Tiny (0.744).

**Real-world suitability.** Suitable as an academic prototype for private self-reflection and for exploring triage; not suitable for diagnosis or as a crisis detector, since 14% of Suicidal test texts received no support resources even with the crisis rule. Six student testers gave a mean SUS score of 85.4.

**Limitations.** Noisy community-based labels, single-seed experiments, a test set that was used repeatedly, a small user test and English only.

**Future improvements.**
1. Collect a new external test set and evaluate the final model on it once.
2. Repeat the main experiments with several seeds and report confidence intervals.
3. Add short, everyday chat messages to the training data to reduce false crisis alarms.
4. Find more Anxiety texts and clearer labels for Depression and Suicidal.
5. Fine-tune a multilingual model on Indonesian data collected with consent, and validate it with counselling professionals.
6. Repeat the user test on the current version with more participants and written answers.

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
| Claude (Anthropic) | Second round: checked the sources of each split, added the Reddit posts, extended the training script, trained E5–E7 and retrained the comparison models | Data, training | Test file unchanged (byte comparison); new unit test for overlaps; candidates compared on the same validation set |
| Claude (Anthropic) | Calibration, 8-bit export and scoring of the website file | Deployment | Test score of the exact website file; model checksum on the live website compared with the repository |
| Claude (Anthropic) | Plain-language results, layout for phones and tablets, tap-through demo conversations | Web application | 28 Python tests, frontend tests, production build from a clean copy, automated browser taps through all ten topics |
| Claude (Anthropic) | Calculated the SUS score and wrote up the user test from the team's summary | User testing | Answers per statement add up to six; score recalculated from the table |
| _[tool used earlier]_ | _[e.g. coding assistant for the Next.js interface]_ | _[component]_ | _[how you checked it]_ |
| _[tool used earlier]_ | _[e.g. debugging the training script]_ | _[component]_ | _[how you checked it]_ |

### 10.2 Errors found in AI-assisted work

- The training script silently overwrote the published result file each time an experiment ran; this was noticed when a published file showed today's date and a different checkpoint hash, and was fixed before any result was used.
- The first version of the analysis script crashed on relative model paths; its output was not used until fixed and re-validated.
- A summary table printed learning rates rounded to four decimals (5 × 10⁻⁵ shown as 0.0001); values in this report were taken from the raw JSON instead.
- An earlier version of this report said that the test set came from a different collection than the training set. The dataset card says it was built from held-out data of the same sources. The text was corrected, and the actual mixture was measured (Section 2.3).
- The AI first assumed that the different source mixture was a main reason for the drop from validation to test. The controlled runs E5 and E6 did not support this: the extra data barely changed the overall test score. The report states the measured result.
- Some of the new Reddit posts contain unusual line-break characters, which made the training script stop with an error when it read the data. The reading code was corrected before the second-round models were trained.
- The first version of the new chat view did not always scroll to the newest reply on phones; automated taps through every topic revealed this before release.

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

[15] W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers," in *Proc. NeurIPS*, 2020.

[16] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019, pp. 3982–3992. Checkpoint: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

[17] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017, pp. 1321–1330.

[18] J. Brooke, "SUS: A 'quick and dirty' usability scale," in *Usability Evaluation in Industry*, P. W. Jordan *et al.*, Eds. London: Taylor & Francis, 1996, pp. 189–194.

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
# Second round (final model)
python -m scripts.prepare_dataset
python -m scripts.check_sources
python -m scripts.download_base_model
python -m scripts.train_transformer --epochs 3 --bf16 --output models/exp-e7-minilm-reddit
python -m scripts.download_base_model --name bert-tiny
python -m scripts.train_transformer --model .cache/bert-tiny --max-length 128 --learning-rate 1e-4 --bf16 --output models/exp-e6-tiny-reddit
python -m scripts.train_baselines --suffix=-reddit --output models/baselines-reddit

# Data of the first round (B, E1-E5). The first-round runs E1-E4 used the training script of commit 3cd2960,
# without warm-up, decay or length batching.
python -m scripts.prepare_dataset --reddit-per-class 0 --output data/mental_health_v1
python -m scripts.train_transformer --data data/mental_health_v1 --epochs 3 --bf16 --output models/exp-e5-minilm
```

### C. Screenshots

![Home page with the topic cards](figures/app_home.png)

*Figure C1. Home page.*

![Chat with support contacts after crisis wording](figures/app_support.png)

*Figure C2. Chat with support contacts after crisis wording.*

![Analysis page with explanation and class probabilities](figures/app_analysis.png)

*Figure C3. Analysis page with a plain-language explanation.*

![Research page with test results](figures/app_research.png)

*Figure C4. Research page with the results of the deployed model.*

### D. Key code: checkpoint selection (from `scripts/train_transformer.py`)

The model is evaluated on validation after every epoch; the weights with the highest validation macro-F1 are kept, and the test set is evaluated only once, after training ends.
