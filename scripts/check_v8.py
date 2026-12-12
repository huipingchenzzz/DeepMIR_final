"""Controls for v8: same audibility formula on real singers; melody score on final mp3 vs a wrong melody vs original backing; clicks at cuts; seams."""
from render_v8 import *
import diag_lag
IDX = {x["id"]: x for x in json.loads((K.DST / "index.json").read_text())["items"]}; R = {}; add = lambda k, v: R.setdefault(k, []).append(v)
from beat_this.inference import Audio2Beats
BT = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False); M = {(x["id"], x["ver"]): x for x in json.loads((OUT8 / "metrics.json").read_text())}
def click(y, t):   # energy jump above 8 kHz in 5 ms at time t against surrounding 100 ms
    z = ss.sosfilt(ss.butter(4, 8000, "high", fs=SR, output="sos"), y[int((t - .1) * SR):int((t + .1) * SR)].mean(1)); e = (z[:len(z) // 220 * 220].reshape(-1, 220) ** 2).mean(1) + 1e-12; return 10 * np.log10(e[18:23].max() / np.median(e))
for q in sorted(x for x in DEMO.iterdir() if x.is_dir()):
    i = q.name; V = json.loads((q / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"]); org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]; g, _ = song_grid(BT(org, SR)[0]); N = snap_notes(IDX[i], v, V["key"], g)
    vo = sf.read(K.DST / "items" / i / "vocal_gap.flac", dtype="float32")[0]; vo = vo if vo.ndim > 1 else np.repeat(vo[:, None], 2, 1); z = np.zeros_like(org); n = min(len(vo), b - a); z[a:a + n] = vo[:n]; add("real singer audible/margin", audible(z, org, IDX[i]["ref_notes"]))
    wr = [[x, y, p + 6] for x, y, p in N]
    for k in LEADS:
        y = sf.read(OUT8 / i / f"v8_{k}.mp3", dtype="float32")[0]; o = sf.read(OUT7 / i / f"v7_{k}.mp3", dtype="float32")[0]; f = lambda s, nn: measure(s.mean(1), dict(ref_notes=nn, ctx_key=V["key"]))["mel_tol"]
        add(k + " mel v8 / wrong melody / v7 / original backing", (f(y, N), f(y, wr), f(o, N), f(org, N)))
        l = diag_lag.lag(y, N, mx=.3); add(k + " |lag| of note attacks in final mix, per quarter", [abs(x[0]) for x in l])
        rms = lambda s, u, w: 20 * np.log10(np.sqrt((s[int(u * SR):int(w * SR)] ** 2).mean()) + 1e-9); add(k + " level change at seams in/out v8, original", (rms(y, 14, 16) - rms(y, 12, 14), rms(y, 30, 32) - rms(y, 28, 30), rms(org, 14, 16) - rms(org, 12, 14), rms(org, 30, 32) - rms(org, 28, 30))); add(k + " peak", np.abs(y).max())
    y = sf.read(OUT8 / i / "v8_piano.mp3", dtype="float32")[0]; c = [x for x in g if 14.2 < x < 29.8]; add("jump >8 kHz at beats: v8, original", (np.median([click(y, t - .006) for t in c]), np.median([click(org, t - .006) for t in c])))
    s = [sf.read(OUT8 / i / f"lead_piano_{k}.flac", dtype="float32")[0] for k in (42, 1, 7)]; add("seed similarity (corr)", np.corrcoef(np.stack([x[a:b].mean(1) for x in s]))[0, 1:])
for k, x in R.items(): print(k, "| mean", np.round(np.mean(x, 0), 3), "| median", np.round(np.median(x, 0), 3), "| min", np.round(np.min(x, 0), 2), "| max", np.round(np.max(x, 0), 2))
