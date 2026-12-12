"""v1 (bar lines) vs v2 (self-similarity) on all MUSDB dev items. True drum stems stand in for the separated ones (speed);
the gap part of the stem is used for scoring only. score = onset similarity (kick/snare/cymbal) with the real gap drums."""
import json, sys, numpy as np, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from drum_layer import continue_drums, SR, START, END
import drum_loop as L
ROOT = Path("/home/md-531-3080/Desktop/DeepMIR_final"); SRC = Path("/media/md-531-3080/新增磁碟區/datasets/musdb18_stems/train")


def one(x):
    y = sf.read(SRC / x["song"] / "drums.flac", start=x["t"] * SR, frames=2097152, dtype="float32")[0]; a, b = int(START * SR), int(END * SR); pre, post, t = y[:a], y[b:], y[a:b]; lv = lambda z: np.sqrt((z ** 2).mean())
    if min(lv(pre), lv(post), lv(t)) < .004: return None           # no drums somewhere: continuation is not defined
    c = json.loads((ROOT / "data/musdb_eval/items" / x["id"] / "context.json").read_text()); T = L.bands(t); r = {"id": x["id"], "song": x["song"]}
    def sc(d):
        if d is None: return 0., 0.
        E = L.bands(d[a:b]); m = int(.03 * L.FS); n = min(E.shape[1], T.shape[1]); return L.sim(E[:, :n], T[:, :n]), max(L.sim(np.roll(E, k, 1)[:, :n], T[:, :n]) for k in range(-m, m + 1, 2))
    try: d1 = continue_drums(pre, post, c["beats"], c["downbeats"])[0]
    except Exception: d1 = None
    r["v1"] = sc(d1)
    for nm, p in PARS.items():
        d, i = L.continue_drums2(pre, post, c["beats"], {**L.PAR, **p}); r[nm] = sc(d)
        if nm == "v2": r["info"] = i
    P = L.bands(pre); n = T.shape[1]; r["oracle_pre"] = max(L.sim(np.resize(P[:, -l:], (3, l)) if 0 else np.tile(P[:, -l:], (1, n // l + 1))[:, :n], T) for l in range(int(L.FS), P.shape[1], 2)); return r


PARS = {"v2": {}, "no_beat": dict(wb=0, w4=0), "no4": dict(w4=0), "long": dict(wl=.08), "w4hi": dict(w4=.12)}
if __name__ == "__main__":
    I = [x for x in json.loads((ROOT / "data/musdb_eval/index.json").read_text())["items"] if x["split"] == "dev"]
    with ProcessPoolExecutor(6) as ex: R = [r for r in ex.map(one, I) if r]
    (ROOT / "outputs/drum_loop_dev.json").write_text(json.dumps(R, default=float)); print("RESULT", len(R), "items with drums,", len({r["song"] for r in R}), "songs")
    for k in ["v1", *PARS]: x = np.array([r[k] for r in R]); print(f"{k:9s} strict {x[:, 0].mean():.3f}  +-30ms {x[:, 1].mean():.3f}  share < .2: {(x[:, 1] < .2).mean():.2f}")
    print(f"oracle lag from the pre side {np.mean([r['oracle_pre'] for r in R]):.3f}"); d = np.array([r["v2"][1] - r["v1"][1] for r in R]); print("v2 better/worse", (d > .02).sum(), (d < -.02).sum())
