# A_MNIST - quick notes

- Final model: 3 conv + 2 linear layers, 98,442 parameters; dropout 0.3, Adam 0.001, 12 epochs, seed 42. Selected dropout using validation only, before the final test.
- Saved run: **99.33% test accuracy**, **67/10,000 errors**, **13.26 minutes** elapsed; all 10 code cells executed, no recorded errors. Metadata specifies Colab T4. Targets met for this run.
- Ablation (three seeds, four epochs): dropout 0.3 gave 98.827% +/- 0.031 points versus 98.740% +/- 0.223 without. Gain 0.087 points < pooled seed std 0.159; no clear consistent advantage.
- Reviewed curves, confusion matrix and 12 errors; replaced outdated unexecuted claims with measured answers. All executed code and outputs preserved exactly; no retraining or additional test evaluation.
- Local venv/smoke-test setup remains available. AI use is disclosed. PDF export is still needed for submission.
