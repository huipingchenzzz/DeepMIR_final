"""Version 6 = clean generated layer (melody + held bass) + the song's own drums; optional bass pulse:
only the low band (<250 Hz) of the generated layer is re-attacked on every kick hit. No new generation."""
from render_v5 import *
import scipy.signal as ss
OUT6 = ROOT / "outputs/v6"; FLOOR = .25


def pulse(g, T):
    n = len(g); t = np.arange(n) / SR; e = np.ones(n)
    for x, y in zip(T, T[1:] + [END]):
        i, j = int(x * SR), int(y * SR); u = t[i:j] - x; e[i:j] = np.maximum(FLOOR, np.exp(-u / max(.18, .45 * (y - x)))) * np.minimum(1, .1 + u / .012); e[max(0, i - int(.02 * SR)):i] *= np.linspace(1, .1, min(i, int(.02 * SR)))
    lo = ss.sosfiltfilt(ss.butter(4, 250, "low", fs=SR, output="sos"), g, axis=0); hi = g - lo; p = lo * e[:, None]; k = np.sqrt((lo[a:b] ** 2).mean() / ((p[a:b] ** 2).mean() + 1e-12)); return hi + p * min(k, 2.)


if __name__ == "__main__":
    OUT6.mkdir(parents=True, exist_ok=True); IDX = {x["id"]: x for x in json.loads((K.DST / "index.json").read_text())["items"]}; rows = []
    for p in sorted(x for x in DEMO.iterdir() if x.is_dir()):
        i = p.name; d = OUT6 / i; d.mkdir(exist_ok=True); V = json.loads((p / "versions.json").read_text()); v = next(x for x in V["v"].values() if x["right"]); org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]; dr = sf.read(OUT5 / i / "drums.flac", dtype="float32")[0]
        old = next(x for x in (ROOT / "outputs/drums15" / i, OUTD / i) if x.exists()); n = min(len(org), len(dr)); T = hits(dr, fix_beats(K.analyse(i))["beats"]); raw = sf.read(old / "raw_st_bass.flac", dtype="float32")[0]
        w = np.zeros(n); w[a:b] = 1; f = SR // 50; r = np.linspace(0, 1, f); w[a:a + f] = r; w[b - f:b] = r[::-1]; D_ = dr[:n] * w[:, None]; G_ = {"own_drums": paste(raw, org)[:n], "own_drums_pulse": paste(pulse(raw, T), org)[:n]}
        tr = sf.read(Path("/media/md-531-3080/新增磁碟區/datasets/musdb18_stems/train") / IDX[i]["song"] / "drums.flac", start=IDX[i]["t"] * SR, frames=2097152, dtype="float32")[0]; TB = LP.bands(tr[a:b])
        for k, g in G_.items():
            y = g + D_; y *= min(1, .99 / np.abs(y).max()); sf.write(d / f"{k}.mp3", y, SR); z = y.mean(1); q = measure(z, dict(ref_notes=v["notes"], ctx_key=V["key"])); E = LP.bands(librosa.effects.percussive(y[a - 2048:b + 2048].T, margin=1.5).T[2048:-2048]); m = min(E.shape[1], TB.shape[1])
            rows.append(dict(id=i, ver=k, mel=q["mel"], bass=q["bass"], timbre_db=q["timbre_db"], drum_match=LP.sim(E[:, :m], TB[:, :m]), bass_sync=sync(g, dr), **quality(z, org[:n].mean(1))))
        print("[done]", i, flush=True)
    (OUT6 / "metrics.json").write_text(json.dumps(rows)); ks = ["mel", "bass", "perc_db", "hiss_db", "drum_dist", "drum_match", "groove", "bass_sync", "timbre_db"]; print("\nRESULT all 20    " + "".join(f"{k:>11s}" for k in ks))
    for k in G_: r = [x for x in rows if x["ver"] == k]; print(f"{k:17s}" + "".join(f"{np.mean([x[q] for x in r]):11.3f}" for q in ks))
    print("DONE")
