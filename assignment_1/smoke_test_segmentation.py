"""Small real-data checks of notebook code; never reads the official test split."""
import ast
import json
import os
import time
from pathlib import Path

os.environ['RUN_SEGMENTATION_FULL'] = '0'
os.environ['MPLBACKEND'] = 'Agg'


def main():
    started = time.perf_counter()
    notebook = Path(__file__).with_name('B_Segmentation_student.ipynb')
    nb = json.loads(notebook.read_text(encoding='utf-8'))
    ns = {'__name__': 'segmentation_smoke'}
    def cell(i):
        return ''.join(nb['cells'][i]['source'])
    def definitions(i):
        tree = ast.parse(cell(i))
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(notebook), 'exec'), ns)

    exec(compile(cell(1), str(notebook), 'exec'), ns)
    torch, np = ns['torch'], ns['np']
    torch.set_num_threads(4)
    torch.hub.set_dir(str(notebook.parent / 'data' / 'torch_hub'))
    definitions(3)
    definitions(6)
    definitions(8)
    definitions(9)
    from PIL import Image
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import OxfordIIITPet
    from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights
    import urllib.request
    urls = [r[0] for r in OxfordIIITPet._RESOURCES]
    urls.append(DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT.url)
    download_bytes = {}
    for url in urls:
        filename = url.rsplit('/', 1)[-1]
        cached = (notebook.parent / 'data' / 'oxford-iiit-pet' / filename if filename.endswith('.gz')
                  else notebook.parent / 'data' / 'torch_hub' / 'checkpoints' / filename)
        if cached.exists() and (cached.parent / ('annotations' if filename.endswith('.gz') else filename)).exists():
            download_bytes[filename] = cached.stat().st_size
        else:
            with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as response:
                download_bytes[filename] = response.headers.get('Content-Length', 'unknown')
    print('Download bytes (compressed archives / model):', download_bytes, flush=True)
    base = OxfordIIITPet(notebook.parent / 'data', split='trainval', target_types='segmentation', download=True)
    ns['MEAN'] = torch.tensor([.485, .456, .406]).view(3, 1, 1)
    ns['STD'] = torch.tensor([.229, .224, .225]).view(3, 1, 1)
    perm = torch.randperm(len(base), generator=torch.Generator().manual_seed(42)).tolist()
    n_train = int(.8 * len(perm))
    tr_ids, va_ids = perm[:n_train][:16], perm[n_train:][:8]
    assert set(tr_ids).isdisjoint(va_ids)
    tr = Subset(ns['PetSeg'](base, train=True), tr_ids)
    va = Subset(ns['PetSeg'](base, train=False), va_ids)
    # Exact flip/resize checks on a real image and mask, with forced random branches.
    raw_image, raw_mask = base[tr_ids[0]]
    assert set(np.unique(np.array(raw_mask))).issubset({1, 2, 3})
    old_random = ns['random'].random
    for flip in [False, True]:
        ns['random'].random = lambda: 0. if flip else 1.
        x, y = tr[0]
        image = raw_image.convert('RGB').resize((256, 256), Image.BILINEAR)
        mask = raw_mask.resize((256, 256), Image.NEAREST)
        if flip:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        expected_x = (ns['TF'].to_tensor(image) - ns['MEAN']) / ns['STD']
        assert torch.equal(x, expected_x)
        assert torch.equal(y, torch.from_numpy(np.array(mask)).long() - 1)
        assert x.shape == (3, 256, 256) and y.shape == (256, 256)
        assert y.dtype == torch.long and set(y.unique().tolist()).issubset({0, 1, 2})
    ns['random'].random = old_random
    print('PASS: real raw/mapped labels, paired resize/flip and disjoint train/validation subsets.', flush=True)
    train_loader = DataLoader(tr, batch_size=8, shuffle=False, num_workers=0)
    val_loader = DataLoader(va, batch_size=8, num_workers=0)
    # Warm up both CUDA training paths on the same first 8 training examples.
    # Discard these weights; separate startup cost from measured tiny-epoch throughput.
    warmup_start = time.perf_counter()
    warm_model = ns['make_model']()
    warm_loader = DataLoader(Subset(tr, range(8)), batch_size=8, num_workers=0)
    for head_only in [True, False]:
        warm_optimizer = ns['make_optimizer'](warm_model, head_only)
        ns['train_epoch_seg'](warm_model, warm_loader, warm_optimizer)
        ns['evaluate_seg'](warm_model, val_loader)
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - warmup_start
    del warm_model, warm_optimizer
    torch.cuda.empty_cache()
    ns['set_seed'](42)
    model = ns['make_model']()
    x, y = next(iter(val_loader))
    model.eval()
    with torch.no_grad():
        logits = model(x.to(ns['device']))['out']
    assert logits.shape == (8, 3, 256, 256) and torch.isfinite(logits).all()
    assert model.aux_classifier is None
    checks = {}
    for head_only in [True, False]:
        if head_only:
            optimizer = ns['make_optimizer'](model, True)
        else:
            old_head_step = optimizer.state[model.classifier[4].weight]['step'].clone()
            ns['set_stage'](model, False)
            optimizer.add_param_group({'params': list(model.backbone.parameters()),
                                       'lr': 1e-4, 'name': 'backbone'})
            assert torch.equal(optimizer.state[model.classifier[4].weight]['step'], old_head_step)
        grouped = [p for g in optimizer.param_groups for p in g['params']]
        assert len({id(p) for p in grouped}) == len(grouped)
        assert {id(p) for p in grouped} == {id(p) for p in model.parameters() if p.requires_grad}
        assert all(p.requires_grad != head_only for p in model.backbone.parameters())
        assert all(p.requires_grad for p in model.classifier.parameters())
        if not head_only:
            lrs = {g['name']: g['lr'] for g in optimizer.param_groups}
            assert lrs['backbone'] < lrs['head']
        else:
            assert len(optimizer.param_groups) == 1
        backbone_before = {k: v.detach().clone() for k, v in model.backbone.state_dict().items()}
        head_before = model.classifier[4].weight.detach().clone()
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = ns['train_epoch_seg'](model, train_loader, optimizer)
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - start
        assert model.backbone.training != head_only
        assert model.classifier[4].weight.grad is not None
        assert torch.isfinite(model.classifier[4].weight.grad).all()
        assert not torch.equal(head_before, model.classifier[4].weight)
        if head_only:
            assert all(p.grad is None for p in model.backbone.parameters())
            assert all(torch.equal(v, model.backbone.state_dict()[k]) for k, v in backbone_before.items())
        else:
            grads = [p.grad for p in model.backbone.parameters() if p.requires_grad]
            assert all(g is not None and torch.isfinite(g).all() for g in grads)
            assert any(g.abs().sum() > 0 for g in grads)
            assert any(not torch.equal(v, model.backbone.state_dict()[k]) for k, v in backbone_before.items())
        start = time.perf_counter()
        miou, iou, pa = ns['evaluate_seg'](model, val_loader)
        val_seconds = time.perf_counter() - start
        assert np.isfinite(loss) and loss > 0
        assert all(0 <= v <= 1 for v in [miou, *iou, pa])
        # Independently reconstruct supplied evaluation on the same tiny validation batch.
        with torch.no_grad():
            pred = model(x.to(ns['device']))['out'].argmax(1).cpu()
        conf = ns['confusion'](pred, y)
        assert conf.sum() == y.numel()
        assert abs(ns['iou_from_conf'](conf).mean().item() - miou) < 1e-10
        assert abs((conf.diag().sum() / conf.sum()).item() - pa) < 1e-10
        label = 'head_only' if head_only else 'unfrozen'
        checks[label] = {'train_images': 16, 'validation_images': 8, 'train_seconds': train_seconds,
                         'validation_seconds': val_seconds, 'smoke_loss': loss, 'smoke_val_miou': miou,
                         'optimizer_lrs': [g['lr'] for g in optimizer.param_groups]}
        print(f'PASS {label}: gradients, parameters/buffers, optimizer coverage and validation metrics; '
              f'train={train_seconds:.2f}s val={val_seconds:.2f}s', flush=True)
    # Hand-calculated IoU and absent-class behaviour preserve supplied definitions.
    conf = torch.tensor([[2, 1, 0], [1, 2, 0], [0, 0, 0]])
    assert torch.allclose(ns['iou_from_conf'](conf), torch.tensor([.5, .5, 0.], dtype=torch.double))
    target = torch.tensor([[0, 0], [1, 2]])
    perfect = ns['confusion'](target, target)
    assert torch.equal(perfect, torch.diag(torch.tensor([2, 1, 1])))
    assert ns['iou_from_conf'](perfect).mean() == 1
    print('PASS: confusion orientation, perfect IoU, absent-class IoU=0.', flush=True)
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    # Extrapolation only; includes entire validation each epoch, excludes setup and diagnostics.
    head_ep = checks['head_only']['train_seconds'] * (n_train // 8) / 2 + checks['head_only']['validation_seconds'] * ((len(base)-n_train+7)//8)
    full_ep = checks['unfrozen']['train_seconds'] * (n_train // 8) / 2 + checks['unfrozen']['validation_seconds'] * ((len(base)-n_train+7)//8)
    projected_minutes = (6 * head_ep + 2 * full_ep) / 60
    report = {'kind': 'smoke_only_not_assignment_results', 'checks': checks, 'download_bytes': download_bytes,
              'warmup_seconds': warmup_seconds,
              'peak_allocated_GiB': peak_gib, 'projected_local_training_validation_minutes': projected_minutes,
              'wall_seconds_including_downloads': time.perf_counter() - started,
              'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
              'test_accessed': False}
    out = notebook.parent / 'segmentation_artifacts' / 'smoke_report.json'
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    print('SMOKE ONLY. No full training, B4 result, final checkpoint or test evaluation.', flush=True)


if __name__ == '__main__':
    main()
