# C_Speech_Emotion — preparation notes

Completed C1–C4, preserving structure, evaluation and preprocessing. Verified
60 recordings per actor, disjoint speakers and the 960/240/240 split; masks
are never reused. C1 includes four actor-1
waveforms, spectrograms and audio players.

The 98,424-parameter CNN uses training-only masking, global pooling and the best
validation checkpoint. Both pooling variants probe 13 states, fitting training-only
scalers and selecting layer/C on validation before testing.
Mean/std share one extraction and recording-aware cache. AI use is disclosed.

Smoke checks passed on 16 training/eight validation recordings:
gradients, checkpoints, scalers, shapes and cache invalidation. Peak allocation:
0.11/0.60 GiB CNN/frozen. Projections: 0.5–5.4 minutes CNN, 2.6 frozen;
full probes, preprocessing and T4 timing remain unverified. Required downloads:
208.5 MB audio + 380.3 MB weights. CUDA torch/torchvision were preserved.
Full metrics remain pending; later revise prose from saved outputs without retraining.

From this directory, PowerShell:

```powershell
..\.venv\Scripts\python.exe smoke_test_speech.py
..\.venv\Scripts\python.exe -m jupyterlab C_Speech_Emotion_student.ipynb
```

Full execution requires `RUN_SPEECH_FULL=1`; exact opt-in commands and Colab T4
instructions are in the notebook's final cell.
