# B_Segmentation — preparation notes

Implemented B1–B4 in the original notebook structure, preserving supplied helpers,
seed-42 splits and metric definitions. Reused the existing CUDA PyTorch environment;
installed nothing. Configuration: 256 pixels, batch eight, zero Windows workers,
AdamW, two head-only plus two unfrozen epochs, backbone/head rates 0.0001/0.001.
The paired head-only control also gets four epochs. Backbone batch-normalization
buffers freeze with its weights; unfreezing preserves head optimizer state.
Validation selects checkpoints before any test evaluation. B4 measures unfreezing,
not the isolated benefit of pretraining; the optional bonus is skipped.

Smoke checks passed on 16 training/eight validation images: labels, paired transforms,
shapes, gradients, freezing, optimizer coverage and hand-checked IoU. Cached smoke:
7.1 seconds including warm-up; peak allocation 0.82 GiB. Throughput projects 5.4
minutes for training/validation only, excluding downloads and test diagnostics;
whole-run T4 timing remains unverified. Initial downloads total 855 MB.

Saved preview outputs include original 21-class predictions. Full training/test
results remain pending. AI assistance is disclosed. After execution, inspect saved
logs/figures and revise markdown without retraining or altering executed outputs.
