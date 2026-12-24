# Demo sequence

1. Open `/research`; explain the four source-defined English categories and dataset provenance.
2. Show the actual test accuracy, macro-F1, class-wise metrics and confusion matrix. Discuss errors rather than claiming clinical accuracy.
3. Open `/analysis`, enter an English example, and show real on-device Transformer inference.
4. Open chat; demonstrate a guided response and explain its source label. Indonesian guidance is unscored.
5. Show the pinned training/export commands, checkpoint hash, test results and remaining limitations.
6. For a live demo without typing, open the home page, choose a topic card and keep tapping the suggested replies. Ten topics are available, each with six to eight messages. The replies are produced by the normal pipeline; the texts are in `frontend/lib/demo-scenarios.ts`.
