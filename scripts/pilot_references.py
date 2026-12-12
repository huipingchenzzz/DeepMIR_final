"""Reference points for the pilot: melody accuracy of (a) the untouched original song span
(chance level) and (b) each conditioning track itself (what the model was actually given)."""
import sys, json, numpy as np, librosa, soundfile as sf, tempfile, os
sys.path.insert(0, "/home/md-531-3080/Desktop/DeepMIR_final/scripts")
from pilot_hum_vs_midi import *
sys.path.insert(0, REPO)
from utils.extract_conditions import extract_melody_one_hot

def score(y, m):
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, y[int(START*SR):int(END*SR)], SR)
        oh = extract_melody_one_hot(f.name)
    nf = oh.shape[1]; ref = np.full(nf, -1)
    for s, e, p in m["ref_notes"]:
        ref[int((s-START)*SR/HOP):int((e-START)*SR/HOP)] = int(p) % 12
    on = ref >= 0; idx = np.flatnonzero(on)
    tol = maximum_filter1d(oh, size=2*int(0.1*SR/HOP)+1, axis=1)
    return float(oh[ref[on], idx].mean()), float(tol[ref[on], idx].mean())

res = {}
for i in range(N_ITEMS):
    d = OUT / f"item{i:02d}"; m = json.loads((d/"meta.json").read_text())
    res.setdefault("original_song", []).append(score(librosa.load(m["song"], sr=SR, mono=True)[0], m))
    for c in CONDS:
        res.setdefault("input_"+c, []).append(score(librosa.load(d/f"cond_{c}.wav", sr=SR, mono=True)[0], m))
(OUT/"references.json").write_text(json.dumps(res, indent=1))
for k, v in res.items(): print(f"{k:16s} strict {np.mean(v,0)[0]:.3f}  tol {np.mean(v,0)[1]:.3f}  per-item {[round(a,2) for a,_ in v]}")
