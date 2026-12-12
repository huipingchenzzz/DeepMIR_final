"""Tempo steadiness that ignores half/double counting: share of beat gaps that are 1/2, 1 or 2 song beats within 8%."""
import json, sys, numpy as np, soundfile as sf, timefit as T
from pathlib import Path; from beat_this.inference import Audio2Beats
t = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False); R = Path(__file__).parent.parent; O = {"original": [], "v6": [], "v7 piano": [], "v7 flute": []}
for d in sorted(x for x in (R / "outputs/v7").iterdir() if x.is_dir()):
    I = R / "data/musdb_eval/items" / d.name; g, p, _ = T.grid(json.loads((I / "context.json").read_text())["beats"])
    for k, f in (("original", I / "backing.flac"), ("v6", R / "outputs/v6" / d.name / "own_drums_pulse.mp3"), ("v7 piano", d / "v7_piano.mp3"), ("v7 flute", d / "v7_flute.mp3")):
        y = sf.read(f, dtype="float32")[0].mean(1); B = t(y, 44100)[0]; B = B[(B > 12.5) & (B < 31.5)]; q = np.diff(B) / p; O[k].append(np.mean(np.min(np.abs(q[:, None] / np.array([.5, 1, 2]) - 1), 1) < .08) if len(q) > 4 else np.nan)
for k, v in O.items(): print(f"{k:9s} steady {np.nanmean(v):.3f}  songs >= .9: {np.sum(np.array(v) >= .9)}/20  lowest {np.round(np.sort(v)[:4], 2)}")
