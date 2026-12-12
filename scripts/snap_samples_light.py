"""No-GPU listening samples: (A) what the score sounds like, (B) amateur hums (HumTrans), melody only."""
import sys, json; sys.path.insert(0, "/home/md-531-3080/Desktop/DeepMIR_final/scripts")
import numpy as np, soundfile as sf, librosa, snap, pilot_like, snap_eval_humtrans as HT
from pilot_hum_vs_midi import synth, octave_shift, SR
from snap_eval_musdb import score, DST, ROOT
O = ROOT / "outputs/snap_demo"; O.mkdir(exist_ok=True); rg = np.random.default_rng(7); out = {}
def wr(f, y): y = y * min(1, .9 / (np.abs(y).max() + 1e-9)); e = np.minimum(1, np.minimum(np.arange(len(y)), np.arange(len(y))[::-1]) / 1300); sf.write(O / f, (y.T * e).T, SR)
def oc(N): o = octave_shift(np.median([n[2] for n in N])); return [(a, b, p + o) for a, b, p in N]
# A) one song, the true melody damaged in known ways
R = json.loads((ROOT / "outputs/snap_musdb_dev.json").read_text())["rows"]; r = next(r for r in sorted(R, key=lambda r: -r["s"]["beat_truekey"]["tol"])); ref = oc([n for n in r["notes"]["original"]]); B = np.load(ROOT / f"data/snap_cache/musdb/{r['id']}.npz")["full"]
bk = sf.read(DST / "items" / r["id"] / "backing.flac", dtype="float32", always_2d=True)[0]; bk *= .048 / np.sqrt((bk ** 2).mean())
def wrong(f): return [(a, b, p + (int(rg.choice([-2, -1, 1, 2])) if rg.random() < f else 0)) for a, b, p in ref]
V = {"exact": ref, "late150": [(a + .15, b + .15, p) for a, b, p in ref], "late300": [(a + .3, b + .3, p) for a, b, p in ref], "wrong30": wrong(.3), "wrong60": wrong(.6), "semitone": [(a, b, p + 1) for a, b, p in ref], "fifth": [(a, b, p - 5) for a, b, p in ref]}; out["scale"] = dict(song=r["song"], v={})
for k, N in V.items():
    t = synth(N, len(bk)); t *= .07 / np.sqrt((t[14 * SR:30 * SR] ** 2).mean()); wr(f"scale_{k}.wav", (bk + t[:len(bk), None])[12 * SR:31 * SR]); out["scale"]["v"][k] = score(N, r["notes"]["original"], B)
# B) random held-out amateur hums
F = HT.f0s(); K = list(F); RK = HT.refkeys(K); HB = HT.humbeats(K); ss = sorted({k.split("_")[1] for k in K}); T = [k for k in K if k.split("_")[1] not in set(ss[::2])]; pick = []
for s in rg.permutation(sorted({k.split("_")[1] for k in T}))[:10]: pick.append(str(rg.choice([k for k in T if k.split("_")[1] == s])))
out["hum"] = []
for i, k in enumerate(pick):
    x, v = F[k]; L, beat = HT.label(k); q = [n[2] % 12 for n in HT.merge(L)]; N0 = pilot_like.notes(x, v); Nv = snap.decode(x, v); dist = lambda N, o: HT.align([(n[2] + o) % 12 for n in HT.merge(N)], q)[0]
    rot = min(range(12), key=lambda o: dist(Nv, o)); key = RK[k]; N1 = snap.decode(x, v, np.roll(np.log(np.exp(HT.PR[key[1]]) / np.exp(HT.PR[key[1]]).sum()), key[0] - rot)); per = beat; grid = np.arange(400) * per; N2, _ = snap.snap_time(N1, HB[k], grid, per, 8 * per); N2 = [(a - 8 * per, b - 8 * per, p) for a, b, p in N2]; m0 = min(0, N2[0][0]); N2 = [(a - m0, b - m0, p) for a, b, p in N2]
    h, sr = sf.read(ROOT / f"data/humtrans/wav/{k}.wav", dtype="float32"); h = h if h.ndim == 1 else h.mean(1); wr(f"hum{i}_0.wav", h * .1 / np.sqrt((h ** 2).mean())); n = int((max(len(h) / sr, N2[-1][1], L[-1][1]) + .3) * SR)
    for j, N in enumerate((N0, N1, N2, [(a, b, p - (rot if rot < 7 else rot - 12)) for a, b, p in L])): y = synth(oc(N), n); wr(f"hum{i}_{j + 1}.wav", y * .1 / np.sqrt((y ** 2).mean()))
    out["hum"].append(dict(id=k, before=max(0, 1 - dist(N0, rot) / len(q)), after=max(0, 1 - dist(N1, rot) / len(q)), n=[len(HT.merge(z)) for z in (N0, N1, L)]))
(O / "light.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out["scale"], indent=0)); [print(h) for h in out["hum"]]
