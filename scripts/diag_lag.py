"""Signed lag of the generated lead against the notes it was asked to play, per 4 s, from pitch tracks."""
from render_v7 import *
IDX = {x["id"]: x for x in json.loads((K.DST / "index.json").read_text())["items"]}
def roll(N, s, e, fps): 
    R = np.zeros((128, int((e - s) * fps)))
    for x, y, p in N: R[p, max(0, int((x - s) * fps)):max(0, int((y - s) * fps))] = 1
    return R
def lag(y, N, win=5., mx=.5):
    """best shift (s) and its score, in windows"""
    C = np.abs(librosa.cqt(librosa.resample(y.mean(1), orig_sr=SR, target_sr=22050), sr=22050, hop_length=256, fmin=librosa.midi_to_hz(36), n_bins=72)); fps = 22050 / 256
    D = np.maximum(np.diff(np.log1p(20 * C / C.max()), axis=1, prepend=0), 0); D[:] = D / (D.max() + 1e-9); out = []
    for c in (16, 20, 24, 28):
        n = [z for z in N if c - 2.5 <= z[0] < c + 2.5]; q = []
        for l in np.arange(-mx, mx + .001, .0116):
            s = 0.
            for x, _, p in n:
                k = int((x + l) * fps); s += max(D[p - 36 + o, max(0, k - 1):k + 2].max() for o in (0, 12, 24) if 0 <= p - 36 + o < 72)
            q.append(s / max(len(n), 1))
        q = np.array(q); j = int(q.argmax()); out.append((round(-mx + .0116 * j, 3), round(float(q[j]), 2), round(float(q[len(q) // 2 - 1:len(q) // 2 + 2].max()), 2)))
    return out
if __name__ == "__main__":
    A = {k: [] for k in LEADS}
    for q in sorted(x for x in DEMO.iterdir() if x.is_dir()):
        i = q.name; V = json.loads((q / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"]); g, p, _ = TF.grid(K.analyse(i)["beats"]); N = snap_notes(IDX[i], v, V["key"], g)
        for k in LEADS: z = lag(sf.read(OUT7 / i / f"lead_{k}.flac", dtype="float32")[0], N); A[k].append(z); print(f"{i[:26]:27s}{k:6s}", " ".join(f"{x[0]:+.3f}({x[1]:.2f}/{x[2]:.2f})" for x in z), f"n={len(N)} g={g[0]:.2f}", flush=True)
    for k in LEADS: z = np.array(A[k]); print(k, "median signed lag per window", np.median(z[..., 0], 0), "| share |lag|>60ms", (np.abs(z[..., 0]) > .06).mean(0))
