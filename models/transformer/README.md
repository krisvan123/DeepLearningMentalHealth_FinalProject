---
language: en
license: apache-2.0
library_name: transformers
pipeline_tag: text-classification
base_model: sentence-transformers/all-MiniLM-L6-v2
---
# MindCare MiniLM Transformer

Fine-tuned from the Apache-2.0 encoder all-MiniLM-L6-v2 at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 (a BERT Transformer with 6 layers and 384 hidden units, 22.7 million parameters).
Model weights: Apache 2.0, retaining the base model's license; see LICENSE.
Source: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

Task: research classification of English text into Anxiety, Depression, Normal and Suicidal (dataset labels, not diagnoses).
Data: sources, revisions and licenses are in ../../research/dataset_manifest.json.

Training: 56,456 examples, learning rate 5e-5 with 10% warm-up and linear decay, 3 epochs, batch size 32, up to 256 tokens, all weights fine-tuned on CPU in bfloat16. Epoch 3 had the best validation macro-F1 (0.833160). Weights are stored in half precision; every score below was measured from this stored file.
Test: 992 reserved examples, accuracy 0.821573, macro-F1 0.822262. The 8-bit ONNX file used by the website scores accuracy 0.819556 and macro-F1 0.820009 on the same examples.
Confidence: logits are divided by a temperature of 1.3285 fitted on validation; scores below 0.55 are shown as uncertain.
Full methodology, per-class results, confusion matrices, runtime and source hashes are in training_report.json.

Limitations: English only, source-defined nonclinical labels, no author IDs, near-duplicate leakage not ruled out, source test is not independent clinical validation. The test file had already been used to evaluate earlier models in this project, and its source mixture informed the choice of extra training data. Do not use for diagnosis or crisis assessment.
