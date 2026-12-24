# Research evidence

The active model is MiniLM run E7. See `models/transformer/training_report.json` for executed metrics and `dataset_manifest.json` for sources, attribution and publisher-declared license.

`results/subset_baseline.json` records a compact 8,000-example run. The full-data experiment uses the same validation/test files and is selected by validation macro-F1, never test accuracy. Use `python -m scripts.compare_models <report1> <report2>` to compare reports only when their evaluation hashes match.

Raw datasets are ignored. Downloads, normalized deduplication, conflicting-label removal, class counts and checksums are reproducible through `python -m scripts.prepare_dataset`. Source-specific and near-duplicate leakage remain limitations. Do not interpret source-defined text categories as medical diagnoses.

`legacy/model_metadata.json` preserves historical Bi-LSTM figures solely for provenance; those figures are not comparable to the new task.

## Experiments (seed 42, batch 32)

All runs share the test file. B and E1-E5 use the first validation file; E6 and E7 use the final one. `analysis/selection_validation.json` scores E3, E5, E6 and E7 on the same final validation file.

| File | Run | Changed variable |
|---|---|---|
| `subset_baseline.json` | B | 2,000 texts per class |
| `exp-e1-lr5e-5.json` | E1 | full data, learning rate 5e-5 (previous deployed model) |
| `exp-e1-rerun.json` | E1 rerun | identical settings, reproducibility and timing on the same machine as E2–E4 |
| `exp-lr2e-5.json` | E2 | learning rate 2e-5 |
| `exp-lr1e-4.json` | E3 | learning rate 1e-4 (best of the first round) |
| `exp-len64.json` | E4 | max length 64 tokens |
| `exp-e5-minilm.json` | E5 | MiniLM, 256 tokens, first data version |
| `exp-e6-tiny-reddit.json` | E6 | BERT-Tiny, final data version with extra Reddit posts |
| `exp-e7-minilm-reddit.json` | E7 | MiniLM, 256 tokens, final data version (deployed; also `transformer.json`) |
| `baseline-*.json`, `baseline-*-reddit.json` | C1, C2 | comparison models on the first and final data version |

`analysis/` holds error analysis and cost measurements from `python -m scripts.analyze_model`; it stores test indices only, never post text. Figures come from `python -m scripts.plot_experiments`.

Other files in `analysis/`: `source_mixture.json` (where each split's texts come from), `calibration.json`, `browser_model_test.json` (the 8-bit website file), `bootstrap_test.json` (uncertainty of test differences), `latency.json` and `safety_coverage.json`.
