# Executed validation

- Deployed checkpoint: MiniLM E7, epoch 3, `f5859456b790788eaf96e3bea21ba9b71ed906a5196a5bba18c28c2d9b9cf792`. It replaced BERT-Tiny E3 (`c56e80b1…`) because it scores higher on the same validation set (macro-F1 0.833 against 0.751).
- Training/validation/test: 56456 / 9963 / 992. The test file is byte-identical to the one used by earlier versions.
- Validation macro-F1: 0.833160; test accuracy: 0.821573; test macro-F1: 0.822262.
- The 8-bit ONNX file loaded by the website (`4765cc50…`): test accuracy 0.819556, macro-F1 0.820009 (`research/analysis/browser_model_test.json`).
- PyTorch and 32-bit ONNX logits matched within 2.4e-6 on four export cases before the 8-bit conversion.
- Calibration on validation: temperature 1.3285, expected calibration error 0.054 to 0.022 on the half that was not used for fitting.
- 28 Python tests passed, including actual inference, HTTP validation, missing-model behavior, overlap checks between splits and report integrity.
- Frontend tests passed: safety, conversation, guided support, all tap orders of the ten demo conversations, ONNX inference and research evidence.
- The production build and smoke tests passed from a clean clone with `npm ci`, the same steps that Vercel runs.
- Automated Chrome checks: home, menu, chat, `/analysis` and `/research` at six screen sizes without cut-off content; all ten demo conversations tapped to the end at phone, sideways-phone and tablet size without errors.
- After deployment, the model checksums served by the public site matched the repository.

These are software and source-dataset checks, not external or clinical validation. Real phones and tablets were simulated with browser screen sizes, not tested as physical devices.
