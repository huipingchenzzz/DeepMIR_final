"""Is 'more similar to the surrounding music' the same as 'more right'? 85 MUSDB dev songs, one gap each.
Candidates for the 16 s gap: the true original, whole-bar copies of the context, one beat repeated (stuck record), context-coloured noise, another song,
and (20 demo songs) real model fills. Context measures never look at the original; 'right' = agreement with the original in time-locked chroma and onsets."""
import sys
from render_v8 import *
import scipy.stats as st
OUTC = ROOT / "outputs/context_study"; OUTC.mkdir(exist_ok=True, parents=True); NAMES = ["original", "copy_bars", "stuck_beat", "noise", "other_song", "model_fill"]
WIN = 4.


class Emb:
    """MERT-v1-95M, layers 4-9 averaged over time (CLAP music gave ~0.99 for everything, noise included, so it is not used)"""
    def __init__(s):
        from transformers import AutoModel, AutoFeatureExtractor
        n = "m-a-p/MERT-v1-95M"; s.m = AutoModel.from_pretrained(n, trust_remote_code=True).eval().cuda(); s.fx = AutoFeatureExtractor.from_pretrained(n, trust_remote_code=True)
    @torch.no_grad()
    def __call__(s, X):
        i = s.fx([librosa.resample(x, orig_sr=SR, target_sr=24000) for x in X], sampling_rate=24000, return_tensors="pt"); return torch.stack(s.m(**{k: v.cuda() for k, v in i.items()}, output_hidden_states=True).hidden_states[4:10]).mean(0).mean(1).cpu().numpy()


def wins(y): n = int(WIN * SR); return [y[k:k + n] for k in range(0, len(y) - n + 1, n // 2)]
def spec(y): z = 10 * np.log10(librosa.feature.melspectrogram(y=y, sr=SR, n_mels=64).mean(1) + 1e-8); return z - z.mean()
def chrm(y): c = librosa.feature.chroma_stft(y=y, sr=SR, n_fft=8192, hop_length=2048); return c
def mean_chroma(y): c = chrm(y).mean(1); c = c - c.mean(); return c / (np.linalg.norm(c) + 1e-9)
def ons(y): o = librosa.onset.onset_strength(y=y, sr=SR, hop_length=512); return (o - o.mean()) / (o.std() + 1e-9)


def noise(ctx, n, rng):
    """stationary noise with the average spectrum and level of the context"""
    S = np.sqrt((np.abs(librosa.stft(ctx, n_fft=2048)) ** 2).mean(1)); z = rng.normal(size=n).astype(np.float32); Z = librosa.stft(z, n_fft=2048); Z = Z / np.sqrt((np.abs(Z) ** 2).mean(1, keepdims=True)) * S[:, None]; return librosa.istft(Z, length=n)


def right(y, o):
    c, d = chrm(y), chrm(o); c = c - c.mean(0); d = d - d.mean(0); ch = float(((c * d).sum(0) / (np.linalg.norm(c, axis=0) * np.linalg.norm(d, axis=0) + 1e-6)).mean()); return ch, float((ons(y) * ons(o)).mean())


if __name__ == "__main__":
    rng = np.random.default_rng(0); I = [x for x in json.loads((K.DST / "index.json").read_text())["items"] if x["split"] == "dev"]; TB = json.loads((ROOT / "outputs/true_beats_dev.json").read_text()); demo = {p.name for p in DEMO.iterdir() if p.is_dir()}; by = {}
    for x in I:
        if x["song"] not in by or x["id"] in demo: by[x["song"]] = x
    L = list(by.values()); n = int(GAP * SR); P = []; FD = OUTC / "fills"; FD.mkdir(exist_ok=True)
    todo = [x for x in L if not (FD / f"{x['id']}.flac").exists()]
    if todo:
        G = Lead()
        for x in todo: sf.write(FD / f"{x['id']}.flac", G([], K.DST / "items" / x["id"] / "backing.flac", "", ctx=True, outdir=str(OUTC), free=True), SR); print("[gen]", x["id"], flush=True)
        del G; torch.cuda.empty_cache()
    E = Emb()
    for j, it in enumerate(L):
        i = it["id"]; org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]
        if np.sqrt((org[a:b] ** 2).mean()) < 1e-3 or len(TB[i]) < 20: continue
        g, _ = song_grid(TB[i]); bd, info = band8(org, org[:a], org[b:], g, [])
        if bd is None: continue
        pre, post = org[:a].mean(1), org[b:].mean(1); ctx = np.concatenate([pre, post]); per = float(np.median(np.diff(g))); gb = g[g < START - .05]; s0, s1 = int(gb[-2] * SR), int(gb[-1] * SR); u = org[s0:s1].mean(1); o2 = sf.read(K.DST / "items" / L[(j + 37) % len(L)]["id"] / "backing.flac", dtype="float32")[0][a:b].mean(1); o2 = o2 * np.sqrt((ctx ** 2).mean() / ((o2 ** 2).mean() + 1e-9))
        C = dict(original=org[a:b].mean(1), copy_bars=bd.mean(1), stuck_beat=np.tile(u, n // len(u) + 1)[:n], noise=noise(ctx, n, rng), other_song=o2); f = FD / f"{i}.flac"
        if f.exists(): C["model_fill"] = sf.read(f, dtype="float32")[0][a:b].mean(1)
        P.append(dict(id=i, song=it["song"], npre=len(wins(pre)), cs=spec(ctx), cc=mean_chroma(ctx), ce=E(wins(pre) + wins(post)), C={k: dict(e=E(wins(y)), spec=spec(y), ch=mean_chroma(y), r=right(y, C["original"]), db=float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9) - 20 * np.log10(np.sqrt((ctx ** 2).mean()) + 1e-9))) for k, y in C.items()}))
        if j % 20 == 0: print(j, len(L), flush=True)
    mu = np.mean([p["ce"].mean(0) for p in P], 0); nz = lambda e: (e - mu) / np.linalg.norm(e - mu, axis=1, keepdims=True); rows = []
    far2 = lambda G: float(G[np.abs(np.subtract.outer(range(len(G)), range(len(G)))) >= 2].mean())
    for p in P:
        ce = nz(p["ce"]); CC = ce @ ce.T; m = p["npre"]; CC[:m, m:] = CC[:m, m:]
        for k, c in p["C"].items(): ge = nz(c["e"]); X = ge @ ce.T; rows.append(dict(id=p["id"], song=p["song"], cand=k, clap=float(X.mean()), spec=-float(np.abs(c["spec"] - p["cs"]).mean()), chroma=float(c["ch"] @ p["cc"]), gg=far2(ge @ ge.T), cc=far2(CC), far=float(CC[:m, m:].mean()), near=float(X.max(1).mean()), right_ch=c["r"][0], right_on=c["r"][1], db=c["db"]))
    (OUTC / "rows.json").write_text(json.dumps(rows)); print("done", len(P))
