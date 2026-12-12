"""Key choice on the MUSDB18 set: real singing, exact answer. usage: musdb_key_eval.py dev|test
Song side uses only the backing outside the gap. Methods were fixed before seeing MUSDB, except
`chroma` (new): melody log-likelihood under the pitch-class distribution of the context audio itself."""
import sys, json, os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from key_choice_auto import *
DST = ROOT / "data/musdb_eval"; GAPB = 16.0; _M = {}


def analyse(i):
    """beats, chords, madmom key, chroma of the two context pieces (cached)"""
    import librosa, soundfile as sf, torch
    from plan_chords import analyse_context, parse_key, SR, START, END
    p = DST / "items" / i; f = p / "context.json"
    if f.exists(): return json.loads(f.read_text())
    torch.set_num_threads(2)
    from madmom.features.key import CNNKeyRecognitionProcessor, key_prediction_to_label
    if "k" not in _M: _M["k"] = CNNKeyRecognitionProcessor()
    c = analyse_context(p / "backing.flac", p / "ctx_chords.json"); y = librosa.load(p / "backing.flac", sr=SR, mono=True)[0]
    z = np.concatenate([y[:int(START * SR)], y[int(END * SR):]]); sf.write(p / "t.wav", z, SR)
    t, m = parse_key(key_prediction_to_label(_M["k"](str(p / "t.wav")))); (p / "t.wav").unlink()
    c["madmom_key"] = [int(t), int(m == "minor")]
    c["chroma"] = librosa.feature.chroma_cqt(y=librosa.resample(librosa.effects.harmonic(z), orig_sr=SR, target_sr=22050), sr=22050).mean(1).tolist()
    f.write_text(json.dumps(c)); return c


def scores(it, c, S, lam, w, src="hum"):
    B = np.array(c["beats"]); b = B[B < 14]; b = b if len(b) > 3 else B[B >= 30]; per = float(np.median(np.diff(b))) if len(b) > 2 else .5
    def seq(a, z):
        t = np.arange(a, z, per) + per / 2; r = np.full(len(t), -1)
        for s, e, i in c["chords"]: r[(t >= s) & (t < e)] = i
        return r
    pre, post = seq(14 % per, 14), seq(30, 47.5); G = max(4, int(round(GAPB / per)))
    nt = [(a / per, z / per, p) for a, z, p in it["hum_notes"]] if src == "hum" else [((a - 14) / per, (z - 14) / per, p + it["hum_transpose"]) for a, z, p in it["ref_notes"]]
    W = weights(nt, G); h = W.sum(0); ch = np.log(np.array(c["chroma"]) / np.sum(c["chroma"]) + 1e-3)
    return dict(old=f_hist(W, tuple(c["madmom_key"])), **auto_scores(W, S, pre, post, lam, w), chroma=np.array([np.roll(h, s) @ ch for s in SHIFTS]))


if __name__ == "__main__":
    split = sys.argv[1]; items = [x for x in json.loads((DST / "index.json").read_text())["items"] if x["split"] == split]; S, lam, w = stats()
    with ProcessPoolExecutor(4) as ex: C = list(ex.map(analyse, [x["id"] for x in items], chunksize=4))
    rng = np.random.default_rng(0); songs = sorted({x["song"] for x in items}); print(f"RESULT {split}: {len(items)} items, {len(songs)} songs"); R = {}
    for src in ("hum", "original_vocal"):
        P = [{m: SHIFTS[int(np.argmax(v))] for m, v in scores(it, c, S, lam, w, src).items()} for it, c in zip(items, C)]; M = list(P[0])
        E = {m: np.array([(p[m] - it["true_shift"]) % 12 for p, it in zip(P, items)]) for m in M}
        for m in M:
            ok = E[m] == 0; by = [ok[[x["song"] == s for x in items]] for s in songs]
            bs = [np.concatenate([by[j] for j in rng.integers(0, len(by), len(by))]).mean() for _ in range(2000)]
            R[f"{src}/{m}"] = float(ok.mean()); print(f"{src:15s}{m:11s} acc {ok.mean():.3f} [{np.percentile(bs, 2.5):.3f},{np.percentile(bs, 97.5):.3f}]  4th/5th {np.isin(E[m], [5, 7]).mean():.3f}  other {(~np.isin(E[m], [0, 5, 7])).mean():.3f}")
    (ROOT / f"outputs/musdb_key_{split}.json").write_text(json.dumps(R, indent=1)); print("DONE")
