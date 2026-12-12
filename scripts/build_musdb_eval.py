"""Build the MUSDB18 evaluation set for hum-driven inpainting (source drive is only read).
Item = 47.55 s window of one song, gap [14, 30] s, gap must contain singing.
  backing.flac  accompaniment without vocals (stereo)          -> the song to repair; its gap is the reference accompaniment
  hum.flac      the singer's gap vocal, mono, transposed by `hum_transpose` semitones and
                time-stretched by `hum_rate`                    -> simulated user hum
  meta.json     song, split, window, true_shift (= -hum_transpose, exact), ref_notes (gap melody in
                the song's key, seconds in the window; from CREPE on the untouched vocal), quality numbers
Splits follow MUSDB18: dev = train songs (tuning), test = test songs (final numbers only).
Audio is for non-commercial research use; do not redistribute.
"""
import json, re, sys, zlib
import numpy as np, librosa, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
SRC = Path("/media/md-531-3080/新增磁碟區/datasets/musdb18_stems")
DST = Path("/home/md-531-3080/Desktop/DeepMIR_final/data/musdb_eval")
SR, TOTAL, START, END = 44100, 2097152 / 44100, 14.0, 30.0
MAX_WIN, HOP = 3, 4410


def slug(s): return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40]
def env(y): n = len(y) // HOP; return np.sqrt((y[:n * HOP].reshape(n, HOP) ** 2).mean(1))


def candidates(a):
    """CPU stage: choose windows, write audio, pYIN pitch of the gap vocal."""
    split, d = a; L = lambda k: sf.read(d / f"{k}.flac", dtype="float32", always_2d=True)[0]
    voc = L("vocals"); n = len(voc)
    if n < TOTAL * SR + SR: return []
    back = L("bass") + L("drums") + L("other"); ev, eb = env(voc.mean(1)), env(back.mean(1))
    va, ba = ev > max(np.percentile(ev, 95) * 10 ** (-25 / 20), 1e-3), eb > max(np.percentile(eb, 95) * 10 ** (-30 / 20), 1e-3)
    c = []
    for t in range(0, int(n / SR - TOTAL)):
        f = lambda z, x, y: z[int((t + x) * 10):int((t + y) * 10)].mean()
        g = f(va, START, END)
        if g >= .6 and min(f(ba, 0, START), f(ba, START, END), f(ba, END, TOTAL)) >= .9: c.append((g, t))
    out = []
    for g, t in sorted(c, reverse=True):
        if len(out) == MAX_WIN * 2: break
        if any(abs(t - o["t"]) < 20 for o in out): continue
        i0 = t * SR; bk = back[i0:i0 + 2097152]; v = voc[i0 + int(START * SR):i0 + int(END * SR)].mean(1)
        iid = f"{slug(d.name)}__{t:03d}"; p = DST / "items" / iid; p.mkdir(parents=True, exist_ok=True)
        sf.write(p / "backing.flac", bk * min(1, .99 / np.abs(bk).max()), SR); sf.write(p / "vocal_gap.flac", v * min(1, .99 / np.abs(v).max()), SR)
        f0, vf, _ = librosa.pyin(librosa.resample(v, orig_sr=SR, target_sr=16000), fmin=65, fmax=1000, sr=16000, frame_length=1024, hop_length=160)
        np.save(p / "pyin.npy", np.where(vf, f0, np.nan)); r = np.random.default_rng(zlib.crc32(iid.encode()))
        tr, rate = int(r.integers(-6, 6)), float(r.uniform(.95, 1.05))
        h = librosa.effects.time_stretch(librosa.effects.pitch_shift(v, sr=SR, n_steps=tr), rate=rate)
        sf.write(p / "hum.flac", h * .9 / np.abs(h).max(), SR)
        out.append(dict(id=iid, song=d.name, split="dev" if split == "train" else "test", t=t, vocal_active=float(g), hum_transpose=tr, true_shift=-tr, hum_rate=rate))
    return out


def crepe(y):
    import torch, torchcrepe
    f, p = torchcrepe.predict(torch.tensor(y)[None], 16000, hop_length=160, fmin=50, fmax=1000, model="full", return_periodicity=True, batch_size=1024, device="cuda")
    return f[0].cpu().numpy(), p[0].cpu().numpy()


def to_notes(f0, per):
    """(start, end, midi) in seconds from the clip start; tuning offset removed."""
    from scipy.ndimage import median_filter
    x, v = librosa.hz_to_midi(f0), per > .5
    if v.sum() < 50: return [], 0.
    tune = np.angle(np.exp(2j * np.pi * x[v]).mean()) / (2 * np.pi)
    q = np.where(v, np.round(median_filter(x - tune, 15)), -1).astype(int); e = np.flatnonzero(np.diff(q)) + 1; out = []
    for a, b in zip(np.r_[0, e], np.r_[e, len(q)]):
        if out and (b - a < 8 or q[a] == out[-1][2]): out[-1][1] = b
        else: out.append([a, b, q[a]])
    return [(a / 100, b / 100, int(p)) for a, b, p in out if p >= 0], float(tune)


if __name__ == "__main__":
    DST.mkdir(parents=True, exist_ok=True); cf = DST / "candidates.json"
    if cf.exists(): C = json.loads(cf.read_text())
    else:
        jobs = [(s, d) for s in ("train", "test") for d in sorted(x for x in (SRC / s).iterdir() if x.is_dir())]; C = []
        with ProcessPoolExecutor(6) as ex:
            for k, r in enumerate(ex.map(candidates, jobs)):
                C += r
                if k % 10 == 0: print("song", k, "candidates", len(C), flush=True)
        cf.write_text(json.dumps(C))
    keep, why, per_song = [], {}, {}
    for c in C:
        p = DST / "items" / c["id"]; R = lambda n: librosa.resample(sf.read(p / n, dtype="float32")[0], orig_sr=SR, target_sr=16000)
        f0, pe = crepe(R("vocal_gap.flac")); py = np.load(p / "pyin.npy"); m = min(len(f0), len(py)); both = (pe[:m] > .5) & ~np.isnan(py[:m])
        d = 12 * np.log2(f0[:m][both] / py[:m][both]); c["voiced"] = float((pe > .5).mean()); c["pitch_agree"] = float((np.abs((d + 6) % 12 - 6) < .5).mean()) if both.sum() else 0.
        nt, tune = to_notes(f0, pe); hn, _ = to_notes(*crepe(R("hum.flac")))
        c.update(tuning=tune, ref_notes=[(a + START, b + START, x) for a, b, x in nt], hum_notes=hn, n_pc=len({x % 12 for *_, x in nt}))
        r = ("too_unvoiced" if c["voiced"] < .4 else "pitch_disagree" if c["pitch_agree"] < .8 else "few_notes" if len(nt) < 12 or len(hn) < 8 else "few_pitches" if c["n_pc"] < 4
             else "song_quota" if per_song.get(c["song"], 0) >= MAX_WIN else None)
        c["rejected"] = r; why[r or "kept"] = why.get(r or "kept", 0) + 1
        if r is None: per_song[c["song"]] = per_song.get(c["song"], 0) + 1; keep.append(c["id"]); (p / "meta.json").write_text(json.dumps(c))
    (DST / "index.json").write_text(json.dumps(dict(items=[c for c in C if c["rejected"] is None], rejected=[{k: c[k] for k in ("id", "rejected", "voiced", "pitch_agree", "n_pc")} for c in C if c["rejected"]])))
    print("DECISIONS", why)
    for s in ("dev", "test"):
        I = [c for c in C if c["rejected"] is None and c["split"] == s]; print(s, "items", len(I), "songs", len({c["song"] for c in I}), "median notes", np.median([len(c["ref_notes"]) for c in I]), "voiced %.2f agree %.2f" % (np.mean([c["voiced"] for c in I]), np.mean([c["pitch_agree"] for c in I])))
    print("DONE")
