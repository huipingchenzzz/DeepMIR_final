"""Why v7 feels off: beat error of band / melody against the original song over the gap, and how audible the lead is."""
from render_v7 import *
from beat_this.inference import Audio2Beats
import sys
BT = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False)
IDX = {x["id"]: x for x in json.loads((K.DST / "index.json").read_text())["items"]}
Q = [(14, 18), (18, 22), (22, 26), (26, 30)]
def near(u, B): return np.array([x - B[np.argmin(np.abs(B - x))] for x in u]) if len(u) and len(B) else np.array([])
def onsets_of(y, N):
    """actual attack time of every planned note in a generated lead: strongest onset within +-0.2 s"""
    m = y.mean(1); o = librosa.onset.onset_strength(y=m, sr=SR, hop_length=441, n_fft=2048); out = []
    for x, _, p in N:
        i = int(x * 100); s = o[max(0, i - 20):i + 21]; out.append((max(0, i - 20) + s.argmax()) / 100 - x if s.max() > .3 * np.percentile(o, 95) else np.nan)
    return np.array(out)
def bandsplit(y):
    S = np.abs(librosa.stft(y.mean(1), n_fft=2048, hop_length=512)) ** 2; return S
R = []
for q in sorted(x for x in DEMO.iterdir() if x.is_dir()):
    i = q.name; d = OUT7 / i; V = json.loads((q / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"]); org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]; pre_d, post_d = DL.separate(org, OUTL / i)
    g, p, _ = TF.grid(K.analyse(i)["beats"]); N = snap_notes(IDX[i], v, V["key"], g); bd, info = band(org, pre_d, post_d, K.analyse(i)["beats"], N, g, p)
    Bo = BT(org, SR)[0]; mix = org.copy(); mix[a:b] = bd; Bb = BT(mix, SR)[0]
    ref = IDX[i]["ref_notes"]; hn = IDX[i]["hum_notes"]; r = dict(id=i, bpm=info["bpm"], grid=[], band=[], mel=[], lead=[], lvl=[], cov=[])
    leads = {k: assemble(org, bd, sf.read(d / f"lead_{k}.flac", dtype="float32")[0], N)[1] for k in LEADS}; Sb = bandsplit(mix); fb = librosa.fft_frequencies(sr=SR, n_fft=2048)
    L = {k: bandsplit(np.pad(z, ((0, max(0, len(org) - len(z))), (0, 0)))[:len(org)]) for k, z in leads.items()}; on = onsets_of(sf.read(d / "lead_piano.flac", dtype="float32")[0], N)
    # each true sung onset vs nearest planned onset of same order (within .6 s)
    ro = np.array([z[0] for z in ref]); no = np.array([z[0] for z in N])
    for s, e in Q:
        O = Bo[(Bo >= s) & (Bo < e)]; h = p / 2; f = lambda u: np.median(np.abs(near(u, O))) if len(O) else np.nan
        r["grid"].append(f(g[(g >= s) & (g < e)])); r["band"].append(f(Bb[(Bb >= s) & (Bb < e)])); x = near(ro[(ro >= s) & (ro < e)], no); r["mel"].append(np.median(np.abs(x)) if len(x) else np.nan)
        x = on[(no >= s) & (no < e)]; r["lead"].append(np.nanmedian(np.abs(x)) if np.isfinite(x).any() else np.nan)
    for k in LEADS:
        aud = []; 
        for x, y, pt in N:
            f0 = 440 * 2 ** ((pt - 69) / 12); u, w = int(x * SR / 512), max(int(x * SR / 512) + 1, int(y * SR / 512)); bins = np.unique(np.concatenate([np.where(np.abs(1200 * np.log2((fb + 1e-9) / (f0 * n))) < 100)[0] if n > 2 else np.where(np.abs(fb - f0 * n) < 30)[0] for n in (1, 2, 3)]))
            aud.append(10 * np.log10((L[k][bins, u:w].sum() + 1e-9) / (Sb[bins, u:w].sum() + 1e-9)))
        r["lvl"].append([float((np.array(aud) > 0).mean()), float(np.median(aud))])
    r["octave"] = float(np.median([z[2] for z in N]) - np.median([z[2] for z in ref])); R.append(r)
    print(f"{i[:28]:28s} bpm {r['bpm']:6.1f} | grid " + " ".join(f"{x:.3f}" for x in r["grid"]) + " | band " + " ".join(f"{x:.3f}" for x in r["band"]) + " | mel " + " ".join(f"{x:.3f}" for x in r["mel"]) + " | lead " + " ".join(f"{x:.3f}" for x in r["lead"]) + f" | piano {r['lvl'][0][0]:.2f} {r['lvl'][0][1]:+.1f}dB flute {r['lvl'][1][0]:.2f} {r['lvl'][1][1]:+.1f}dB oct {r['octave']:+.0f} rate {IDX[i]['hum_rate']:.3f}", flush=True)
for k in ("grid", "band", "mel", "lead"): print(k, np.nanmean([r[k] for r in R], 0).round(3))
print("audible share / median dB", np.mean([r["lvl"] for r in R], 0).round(2))
