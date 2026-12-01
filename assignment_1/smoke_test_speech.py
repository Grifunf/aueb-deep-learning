"""Light real-audio train/validation checks. Never trains full systems or reads test audio."""
import ast
import base64
import json
import os
import time
from pathlib import Path

os.environ['RUN_SPEECH_FULL'] = '0'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'


def main():
    import nbformat
    notebook = Path(__file__).with_name('C_Speech_Emotion_student.ipynb')
    os.chdir(notebook.parent)
    if Path('speech_artifacts/test_started.json').exists():
        raise RuntimeError('Final evaluation has started. Preserve the executed notebook and review saved results instead.')
    nb = nbformat.read(notebook, as_version=4)
    ns = {'__name__': 'speech_smoke'}

    def cell(i):
        return nb.cells[i].source

    def execute(i):
        exec(compile(cell(i), f'{notebook.name}:cell{i}', 'exec'), ns)

    def definitions(i):
        tree = ast.parse(cell(i))
        nodes = [node for node in tree.body
                 if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), f'{notebook.name}:cell{i}', 'exec'), ns)

    for i, c in enumerate(nb.cells):
        if c.cell_type == 'code':
            tree = ast.parse(c.source)
            stores = [node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
                      and isinstance(node.ctx, ast.Store) and node.id in ('tr', 'va', 'te')]
            assert not stores or (i == 5 and stores == ['tr', 'va', 'te'])
    execute(1)
    execute(2)
    execute(4)  # download/list only; no waveform decoding
    definitions(5)
    torch, np = ns['torch'], ns['np']
    ns.update(SR=16000, DUR=4., L=64000,
              EMOTIONS=['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised'])
    labels, actors = map(np.array, zip(*[ns['parse'](f) for f in ns['files']]))
    train_mask, val_mask, test_mask = ns['verify_splits'](labels, actors)
    mask_copies = [m.copy() for m in (train_mask, val_mask, test_mask)]
    ns.update(labels=labels, actors=actors, tr=train_mask, va=val_mask, te=test_mask)
    for mask in (train_mask, val_mask, test_mask):
        mask.flags.writeable = False
    selected = []
    for actor, per_emotion in [(1, 2), (17, 1)]:
        for emotion in range(8):
            selected.extend(np.flatnonzero((actors == actor) & (labels == emotion))[:per_emotion].tolist())
    assert len(selected) == 24 and not np.any(test_mask[selected])
    print('SMOKE: preprocessing 24 training/validation recordings...', flush=True)
    start = time.perf_counter()
    waves = np.stack([ns['load_fixed'](ns['files'][i]) for i in selected])
    preprocessing_seconds = time.perf_counter() - start
    print(f'SMOKE: preprocessing finished in {preprocessing_seconds:.1f}s.', flush=True)
    assert waves.shape == (24, 64000) and waves.dtype == np.float32 and np.isfinite(waves).all()
    assert (np.abs(waves).max(axis=1) > 0).all()
    # Sparse alignment for the supplied boolean-mask loaders; test rows remain zeros
    # and are never iterated. Only the 24 authorized examples above are decoded.
    ns['X'] = np.zeros((1440, 64000), dtype=np.float32)
    ns['X'][selected] = waves
    definitions(9)
    from torch.utils.data import DataLoader, TensorDataset
    train_tensor = torch.from_numpy(waves[:16])
    val_tensor = torch.from_numpy(waves[16:])
    local_labels = labels[selected]
    train_loader = DataLoader(TensorDataset(train_tensor, torch.from_numpy(local_labels[:16])), batch_size=16)
    val_loader = DataLoader(TensorDataset(val_tensor, torch.from_numpy(local_labels[16:])), batch_size=8)
    ns['waveform_key'] = 'smoke-only-not-a-full-data-cache'
    definitions(10)
    ns['set_seed'](42)
    model = ns['AudioCNN']().to(ns['device'])
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count <= 500_000
    mel = model.front(train_tensor[:2].to(ns['device']))
    assert mel.shape == (2, 1, 64, 251) and torch.isfinite(mel).all()
    augment_calls = []
    handle = model.augment.register_forward_hook(lambda *args: augment_calls.append(True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # One warm-up update, then one timed update on the same small training subset.
    ns['run_epoch'](model, train_loader, optimizer)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    ns['run_epoch'](model, train_loader, optimizer)
    torch.cuda.synchronize(); train_batch_seconds = time.perf_counter()-start
    assert len(augment_calls) == 2
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)
    assert model.features[0].weight.grad.abs().sum() > 0
    start = time.perf_counter()
    ns['run_epoch'](model, val_loader)
    torch.cuda.synchronize(); val_batch_seconds = time.perf_counter()-start
    assert len(augment_calls) == 2  # eval never calls SpecAugment
    model.eval()
    with torch.no_grad():
        before = model(val_tensor.to(ns['device'])).cpu()
        assert torch.equal(before, model(val_tensor.to(ns['device'])).cpu())
    scratch = ns['CACHE'] / 'smoke'; scratch.mkdir(parents=True, exist_ok=True)
    checkpoint = scratch / 'cnn_smoke.pt'
    ns['save_checkpoint'](model, checkpoint, 1, .0)  # fixture metadata, not a reported score
    with torch.no_grad():
        next(model.parameters()).add_(1)
    restored = ns['restore_checkpoint'](model, checkpoint)
    with torch.no_grad():
        assert torch.equal(before, model(val_tensor.to(ns['device'])).cpu())
    assert restored['best_epoch'] == 1
    handle.remove()
    print('SMOKE: CNN gradients, modes and checkpoint checks passed.', flush=True)
    cnn_peak_gib = torch.cuda.max_memory_allocated()/2**30
    del model, optimizer, mel, before
    torch.cuda.empty_cache()

    # Render C1 with actual training recordings, preserving original global file order.
    inspection_emotions = (0, 2, 3, 4)
    inspection_ids = [next(i for i, f in enumerate(ns['files'])
                           if Path(f).name == f'03-01-{e+1:02d}-01-01-01-01.wav') for e in inspection_emotions]
    for i in inspection_ids:
        assert i in selected
    import matplotlib.pyplot as plt
    from IPython.utils.capture import capture_output
    with capture_output() as captured:
        execute(7)
    # Agg does not emit notebook figures, so embed the exact generated C1 PNG explicitly.
    png = (ns['ARTIFACTS'] / 'C1_inspection.png').read_bytes()
    outputs = [nbformat.v4.new_output('display_data', data={'image/png': base64.b64encode(png).decode()}, metadata={})]
    # A CLI process has no active IPython shell, so capture_output cannot publish
    # display(Audio(...)). Render those exact four display objects explicitly.
    for idx in inspection_ids:
        label = f"**Actor 1 — {ns['EMOTIONS'][labels[idx]]}** (`{Path(ns['files'][idx]).name}`)"
        outputs.append(nbformat.v4.new_output('display_data', data={'text/markdown': label}, metadata={}))
        audio = ns['Audio'](ns['X'][idx], rate=16000, normalize=False)
        outputs.append(nbformat.v4.new_output('display_data', data={'text/html': audio._repr_html_()}, metadata={}))
    printed = '\n'.join(line for line in captured.stdout.splitlines() if not line.startswith('<IPython.')) + '\n'
    outputs.append(nbformat.v4.new_output('stream', name='stdout', text=printed))
    nb.cells[7].outputs = outputs
    nb.cells[7].execution_count = 1
    plt.close('all')

    # Load pretrained frozen weights and extract just 24 train/validation recordings.
    definitions(12)
    ns.update(MODEL_ID='facebook/wav2vec2-base', MODEL_REVISION='0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8',
              PREPROCESS={'sr':16000, 'duration':4., 'trim_db':30, 'mono':True, 'res_type':'soxr_hq',
                          'librosa':ns['librosa'].__version__, 'crop':'first samples; right zero pad'})
    ns['w2v'] = ns['load_w2v']()
    print('SMOKE: pinned frozen weights loaded.', flush=True)
    assert not ns['w2v'].training and not any(p.requires_grad for p in ns['w2v'].parameters())
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    start = time.perf_counter()
    names = [str(Path(ns['files'][i]).as_posix()) for i in selected]
    real_extract = ns['extract']
    extraction_called = False
    def measured_extract(*args, **kwargs):
        nonlocal extraction_called
        extraction_called = True
        return real_extract(*args, **kwargs)
    ns['extract'] = measured_extract
    means, stds, key = ns['cached_extract'](waves, names, scratch)
    torch.cuda.synchronize(); extraction_seconds = time.perf_counter()-start
    extraction_peak_gib = torch.cuda.max_memory_allocated()/2**30
    assert means.shape == stds.shape == (24, 13, 768)
    # Force cache-hit verification to fail if an extraction would occur.
    def forbid_extract(*args, **kwargs):
        raise AssertionError('A cache hit must not rerun wav2vec2')
    ns['extract'] = forbid_extract
    reused_mean, reused_std, reused_key = ns['cached_extract'](waves, names, scratch)
    assert key == reused_key and np.array_equal(means, reused_mean) and np.array_equal(stds, reused_std)
    # Reordering identities or modifying waveforms must invalidate the cache.
    for changed_waves, changed_names in [(waves, names[::-1]), (waves * .9, names)]:
        try:
            ns['cached_extract'](changed_waves, changed_names, scratch)
        except AssertionError as e:
            assert 'cache hit' in str(e)
        else:
            raise AssertionError('Cache failed to invalidate changed inputs')
    ns['extract'] = real_extract
    revision = ns['w2v'].config._commit_hash
    del ns['w2v']
    torch.cuda.empty_cache()
    definitions(13)
    tiny_train = np.arange(24) < 16
    tiny_val = ~tiny_train
    start = time.perf_counter()
    combined = np.concatenate([means, stds], axis=2)
    with capture_output():
        mean_probe = ns['fit_probes'](means, local_labels, tiny_train, tiny_val, c_grid=(.1,))
        std_probe = ns['fit_probes'](combined, local_labels, tiny_train, tiny_val, c_grid=(.1,))
    probe_seconds = time.perf_counter()-start
    assert len(mean_probe['trials']) == len(std_probe['trials']) == 13
    for features, probe in [(means, mean_probe), (combined, std_probe)]:
        layer = probe['selection']['layer']
        scaler = probe['model'].named_steps['scaler']
        assert scaler.n_samples_seen_ == 16
        assert np.allclose(scaler.mean_, features[tiny_train, layer].mean(0), atol=1e-7)
        path = scratch / f'probe_{features.shape[2]}.joblib'
        ns['joblib'].dump(probe['model'], path)
        loaded = ns['joblib'].load(path)
        assert np.array_equal(loaded.predict(features[tiny_val, layer]),
                              probe['model'].predict(features[tiny_val, layer]))
    assert all(np.array_equal(a,b) for a,b in zip(mask_copies, (ns['tr'], ns['va'], ns['te'])))
    assert not (ns['ARTIFACTS'] / 'test_started.json').exists()
    summary = {
        'scope': '24 real recordings: 16 actor-1 training, 8 actor-17 validation; no test audio or final metrics',
        'torch': torch.__version__, 'torchaudio': ns['torchaudio'].__version__,
        'gpu': torch.cuda.get_device_name(0), 'model_revision': revision,
        'cnn_parameters': count, 'logmel_shape': [2,1,64,251], 'frozen_shape_per_pool': list(means.shape),
        'preprocessing_seconds_24': preprocessing_seconds,
        'cnn_train_batch16_seconds_warm': train_batch_seconds,
        'cnn_validation_batch8_seconds': val_batch_seconds, 'cnn_peak_gib': cnn_peak_gib,
        'frozen_24_seconds_including_cache_io': extraction_seconds if extraction_called else None,
        'representation_cache_hit': not extraction_called,
        'cache_read_seconds': extraction_seconds if not extraction_called else None,
        'frozen_peak_gib': extraction_peak_gib if extraction_called else None, 'tiny_probes_seconds': probe_seconds,
        'projected_cnn_30_epochs_minutes': 30*(60*train_batch_seconds+30*val_batch_seconds)/60,
        'projected_frozen_1440_minutes': extraction_seconds if extraction_called else None,
        'timing_limit': 'Projections only; exclude downloads, full-data preprocessing, full-size probes, plotting and contention.',
        'checks': ['speaker separation/counts', 'finite real audio and logmel', 'finite CNN gradients',
                   'augmentation train only', 'deterministic eval', 'checkpoint round trip',
                   '13 hidden states and population std', 'representation cache hit/invalidation',
                   '13-layer tiny probes for both pools', 'train-only scalers', 'probe checkpoint round trip'],
    }
    (ns['ARTIFACTS'] / 'smoke_checks.json').write_text(json.dumps(summary, indent=2))
    nbformat.validate(nb)
    nbformat.write(nb, notebook)
    print(json.dumps(summary, indent=2), flush=True)
    print('PASS: smoke checks only. Full training/extraction and official test evaluation remain pending.', flush=True)


if __name__ == '__main__':
    main()
