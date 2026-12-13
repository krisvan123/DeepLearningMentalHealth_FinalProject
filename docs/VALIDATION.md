# Executed validation

- Selected full-data BERT checkpoint (E3, learning rate 1e-4, epoch 3): `c56e80b198224c9a926cef44f2273f2f77ba27a0e069157c261d7d1bfc4af9b6`. It replaced the earlier learning-rate 5e-5 checkpoint `b629b756…` because it has the higher validation macro-F1 (0.797664 vs 0.792445).
- Training/validation/test: 41156 / 7263 / 992.
- Validation macro-F1: 0.797664; test accuracy: 0.744960; test macro-F1: 0.743930.
- 27 Python tests passed against the selected checkpoint, including actual inference, HTTP validation, missing-model behavior, latest-message preservation, data leakage fixtures and report integrity.
- Frontend: conversation, guided-response, demo and research-evidence tests passed; actual ONNX inference verified.
- Next.js production build and production route smoke tests passed.
- Headless Chromium: actual on-device classification at /analysis, real metrics at /research, Indonesian greeting chat and mobile-width overflow check passed. No page errors or external requests were observed during that check.
- PyTorch/ONNX logits matched within 1.2e-6 absolute error on four export cases.

These are software and source-dataset checks, not external or clinical validation. The smaller 8,000-example experiment is retained separately; the full-data checkpoint was selected using validation macro-F1, not test results. Deployment on the public production site was not performed during this change.
