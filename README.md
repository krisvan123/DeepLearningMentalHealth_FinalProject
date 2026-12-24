---
title: MindCare Transformer API
emoji: 🧠
colorFrom: gray
colorTo: black
sdk: docker
app_port: 7860
pinned: false
---

# MindCare — Transformer-based Mental Health Text Classification

MindCare is a deep learning coursework project using a **pretrained BERT-family Transformer (MiniLM)** for neural classification. It fine-tunes the encoder with PyTorch / Hugging Face and runs the same checkpoint in the browser using Transformers.js / ONNX. Next.js hosts the interface; a FastAPI backend is also available for local experiments.

| Deployed model | Previous version | Current version |
|---|---:|---:|
| Encoder | BERT-Tiny, 4.4 M parameters | MiniLM, 22.7 M parameters |
| Training texts | 41,156 | 56,456 |
| Input length | 128 tokens | 256 tokens |
| Test macro-F1 (992 texts) | 0.744 | **0.822** |
| Test accuracy | 0.745 | **0.822** |
| Suicidal recall | 0.718 | **0.831** |
| Download in the browser | 17.6 MB | 23.1 MB (8-bit; test macro-F1 0.820) |

The four English **text categories** are `Anxiety`, `Depression`, `Normal` and `Suicidal`, retaining the dataset's names. They are not diagnoses. Chat responses are controlled templates/rules, explicitly distinguished from model predictions. The Transformer is a classifier, not a generative chatbot. Indonesian guidance stays unscored because the classifier has not been validated in Indonesian.

## Run the website

Use Node.js 22+:

```bash
cd frontend
ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm ci
npm run dev
```

Open http://localhost:3000. `/analysis` always runs actual Transformer inference. `/research` shows checkpoint-matched test metrics, confusion matrix, per-class scores and training curves. The trained ONNX checkpoint is included; no API key or Python inference server is required for the website. On first use, about 23 MB of model weights plus the WebAssembly runtime are downloaded. User text is processed on the device.

The build copies the pinned WebAssembly runtime to local static files, avoiding CDN dependence. For Vercel, use `frontend` as the root directory, `npm run build` as the build command, and set `ONNXRUNTIME_NODE_INSTALL_CUDA=skip` for dependency installation. No obsolete LocalTunnel address is used.

## Dataset and provenance

Source: [ourafla / Mental Health Text Classification Dataset](https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset/tree/e47ef4f68a0d28d9f174cb8af2323400b14f1a73), revision `e47ef4f68a0d28d9f174cb8af2323400b14f1a73`.

The publisher declares **CC BY 4.0**. Attribution and upstream sources are recorded in [research/dataset_manifest.json](research/dataset_manifest.json). This is a publisher license declaration, not an independent audit of original collection consent. Raw social-media posts are downloaded locally into ignored `data/` and are not republished in this repository or website.

The pinned files actually contain 49,612 training rows and 992 test rows. Preparation removes contradictory labels and normalized exact duplicates, including training/test overlaps. The source test split stays reserved. A stratified 15% of the remaining training pool becomes validation.

**Extra Reddit posts.** `scripts/check_sources.py` shows that every Normal and Suicidal text in the published test file comes from one Reddit collection (r/teenagers and r/SuicideWatch), which supplies only 12% and 19% of those classes in the published training file. Preparation therefore adds 6,000 new posts per class for Normal, Depression and Suicidal from [the same public collection](https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch), read through a pinned [copy](https://huggingface.co/datasets/joshyii/suicide_depression_detection). Posts that already exist in any split, or that share a run of twelve words with a test or validation text, are skipped. The test file is unchanged. In a controlled comparison the extra posts changed the test macro-F1 only slightly (+0.010 for MiniLM, +0.000 for BERT-Tiny), but recall on Normal posts of more than 60 words rose from 0.68 to 0.84; most of the overall gain comes from the larger encoder and longer input (see [the report](docs/TECHNICAL_REPORT.md), Section 7.3). That copy declares no license, so the posts are only downloaded locally for this coursework.

The result is **56,456 train / 9,963 validation / 992 test** examples. `--reddit-per-class 0` rebuilds the earlier 41,156 / 7,263 / 992 version. The report records actual counts, class distributions and SHA-256 checksums; the dataset card's different row count is not silently copied.

## Reproduce training and browser export

Use Python 3.12. A GPU is optional; the included compact model was trained on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python -m scripts.prepare_dataset
python -m scripts.download_base_model
python -m scripts.train_transformer --epochs 3 --bf16 --output models/new-run
python -m scripts.export_browser_model --model models/new-run --output /tmp/new-export
python -m scripts.calibrate_model --model /tmp/new-export     # add --threshold to store it in that folder's config.json
```

Copy the temperature into `models/new-run/config.json` (`mindcare_temperature`) before the final export. `--bf16` is fast only on CPUs or GPUs with bfloat16 support; leave it out otherwise.

Training refuses to overwrite a nonempty output directory. To run a smaller experiment, add `--max-train-per-class 2000`; validation and test remain complete. The base encoder is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Apache 2.0). The earlier BERT-Tiny experiments use `python -m scripts.download_base_model --name bert-tiny` and `--model .cache/bert-tiny --max-length 128`. All encoder weights are fine-tuned; the deployed app uses no CNN, LSTM or recurrent fallback.

### Comparison models

Two comparison models use the same splits and the same rule (select on validation macro-F1, test once):

```bash
python -m scripts.train_baselines --suffix=-reddit --output models/baselines-reddit   # TF-IDF + Logistic Regression, then a Bi-LSTM trained from scratch
```

Results are written to `research/results/baseline-tfidf-lr-reddit.json` and `baseline-bilstm-reddit.json`. The files without `-reddit` belong to the first data version.

### Figures, latency and example predictions

```bash
python -m scripts.analyze_model --model models/transformer --output research/analysis/e7_minilm.json
python -m scripts.benchmark_latency      # all compared models, same process and machine
python -m scripts.make_figures           # docs/figures/*.png from research/results and research/analysis
python -m scripts.predict "I can't stop worrying about my exams."
python -m scripts.evaluate_model frontend/public/models/mindcare-minilm --split test   # the exact file the website loads
python -m scripts.bootstrap_test BERT-Tiny=models/exp-e6-tiny-reddit MiniLM=models/transformer   # certainty of test differences
python -m scripts.check_sources          # where each split's texts come from
```

The Bi-LSTM here is a comparison run on the current 4-class data; it is unrelated to the earlier 8-class Bi-LSTM prototype. These checkpoints are not deployed.

Checkpoint selection uses validation macro-F1 only. The test split is evaluated after selection. `training_report.json` records the selected epoch, training history, real metrics, runtime versions and source fingerprints. The exporter checks PyTorch/ONNX numerical parity, writes an 8-bit copy for the website, and the publisher refuses mismatched weights or inconsistent confusion matrices. Review a new experiment before replacing the active `models/transformer/` directory and exporting its browser counterpart together.

## Optional Python API

```bash
python -m backend.server
```

- `GET /health` returns actual checkpoint readiness.
- `POST /api/analyze` accepts `{"message":"I feel nervous about tomorrow."}` and returns raw category scores.
- `POST /api/chat` adds controlled response routing and optional bounded history.

Set `MINDCARE_MODEL_PATH` to select another locally trained checkpoint. Inference loads local safetensors only; it does not download a model or silently initialize random weights. The classifier receives the current message, matching its training distribution. History is used by conversation routing, so old context cannot push a short new message out of the token window.

## Verification

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
cd frontend
npm test
npm run build
node scripts/smoke-production.cjs
```

CI checks data leakage fixtures, score integrity, real checkpoint inference, conversation regressions and production builds. Unit tests are not evidence of classification quality; see [the executed experiment](models/transformer/training_report.json).

## Limitations

Scores are calibrated on the validation split (temperature 1.3285) and results below 0.55 are shown as uncertain; this is not proven OOD detection. The test file was already used to evaluate earlier models in this project and its source mixture guided the choice of extra data, so its score is slightly optimistic. The model can also raise a false alarm on short messages such as "Help me please"; the app then only shows support contacts. The dataset lacks reliable author IDs, so normalized exact deduplication cannot exclude near-duplicate or author-level leakage. Source-provided test results do not establish clinical performance, Indonesian performance or generalization to private conversations. Explicit crisis support is an independent rule, not a clinical risk assessment. Its English and Indonesian cues live in `frontend/lib/safety-patterns.json`, shared by the browser and the Python API and checked against `tests/fixtures/safety_cases.json`; it runs before every other rule, and a confident `Suicidal` score also shows the support resources. No keyword list can catch every phrasing.

The previous eight-class Bi-LSTM used different labels and data. Its historical 74.5% validation accuracy is not directly comparable with this experiment. Historical documentation is preserved in `docs/archive/`; active results are linked above. Additional benchmarking should use validation data for decisions and a fresh external test set for independent claims.
