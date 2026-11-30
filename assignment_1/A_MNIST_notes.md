# A_MNIST - quick notes

- CNN: 3 conv + 2 linear layers, 98,442 parameters. Compare dropout 0/0.3 over seeds 42-44 (four epochs each); select by validation mean, then train 12 epochs from scratch and test once.
- Local `.venv`: CUDA PyTorch 2.5.1, torchvision 0.20.1, plotting/scikit-learn and JupyterLab installed; dependency checks pass. Windows loaders use zero workers.
- Smoke test passed on GTX 1660 Ti: 1,024 training images and 256 validation images per variant; weights, finite metrics, prediction and confusion counts checked. Cold/warm epochs: 3.26/0.52 seconds. No official test examples evaluated.
- Full training, ablation results, plots, 99% accuracy and T4 runtime remain unverified. Rough local runtime estimate: 15-30 minutes, not measured. Measured answers populate on execution; no PDF yet.
- Run from project root: `.\.venv\Scripts\python.exe -m jupyterlab assignment_1\A_MNIST_student.ipynb`. Select **Python (MNIST .venv)**, Run All Cells, inspect, save and export PDF. AI assistance is disclosed.
