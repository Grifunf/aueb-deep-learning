"""Light MNIST training check; uses training data only, never the test split."""
import json
import time
from pathlib import Path


def main():
    notebook_path = Path(__file__).with_name("A_MNIST_student.ipynb")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    namespace = {"__name__": "mnist_smoke_test"}
    for prefix in ("import torchvision", "class SimpleCNN", "def run_epoch"):
        source = next(c for c in code_cells if c.startswith(prefix))
        exec(compile(source, str(notebook_path), "exec"), namespace)

    torch = namespace["torch"]
    np = namespace["np"]
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms
    from sklearn.metrics import confusion_matrix

    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))
    ])
    data = datasets.MNIST(notebook_path.parent / "data", train=True,
                          download=True, transform=transform)
    train_loader = DataLoader(Subset(data, range(1024)), batch_size=128,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(data, range(1024, 1280)), batch_size=128,
                            num_workers=0)
    device = namespace["device"]
    torch.set_num_threads(4)
    for dropout in (0.0, 0.3):
        namespace["set_seed"](42)
        model = namespace["SimpleCNN"](dropout=dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        before = next(model.parameters()).detach().clone()
        torch.cuda.synchronize()
        start = time.perf_counter()
        history = namespace["fit"](model, train_loader, val_loader, optimizer, epochs=1)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert not torch.equal(before, next(model.parameters()).detach())
        assert all(np.isfinite(values).all() for values in history.values())
        assert all(0 <= history[k][0] <= 1 for k in ("tr_acc", "va_acc"))
        print(f"PASS dropout={dropout}: train/validation, gradients, finite metrics; {elapsed:.2f}s")

    # Reuse the supplied predictor definition, but do not run its test evaluation.
    import ast
    prediction_source = next(c for c in code_cells if c.startswith("@torch.no_grad()"))
    function = ast.parse(prediction_source).body[0]
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(notebook_path), "exec"), namespace)
    predictions, targets = namespace["predict"](model, val_loader)
    matrix = confusion_matrix(targets, predictions, labels=np.arange(10))
    assert predictions.shape == targets.shape == (256,)
    assert matrix.shape == (10, 10) and matrix.sum() == 256
    print("PASS prediction and confusion matrix on 256 held-out training images.")
    print(f"GPU: {torch.cuda.get_device_name(0)}; PyTorch: {torch.__version__}")
    print("Smoke test only: no official test examples evaluated, no full ablation, no final-model accuracy.")


if __name__ == "__main__":
    main()
