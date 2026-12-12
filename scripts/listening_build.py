"""Blind listening test, clips: 12 random dev songs (+1 practice) x original / bar copy / free model fill / other song (attention check).
Writes outputs/listening/clips/<code>.flac and the secret key.json. Songs are drawn at random, not chosen by ear."""
from render_v8 import *
import secrets
from context_similarity_study import OUTC
OL = ROOT / "outputs/listening"; CTX = 5.; CONDS = ["original", "copy_bars", "model_fill", "other_song"]


def seam(gap, org, f=int(.02 * SR)):
    """gap pasted into the untouched song with 20 ms equal-power cross-fades against the original's first / last 20 ms"""
    o = org.copy(); r = np.linspace(0, 1, f)[:, None]; z = gap[:b - a].copy(); z[:f] = z[:f] * np.sqrt(r) + org[a:a + f] * np.sqrt(1 - r); z[-f:] = z[-f:] * np.sqrt(1 - r) + org[b - f:b] * np.sqrt(r); o[a:b] = z; return o


class VAE:
    """Stable Audio Open autoencoder round trip: every version gets the same codec colour, so listeners compare music, not sound quality"""
    def __init__(s):
        from diffusers import AutoencoderOobleck
        s.m = AutoencoderOobleck.from_pretrained("stabilityai/stable-audio-open-1.0", subfolder="vae", torch_dtype=torch.float32).eval().cuda()
    @torch.no_grad()
    def __call__(s, y):
        n = len(y); m = int(np.ceil(n / 2048) + 8) * 2048; x = torch.tensor(np.pad(y, ((8192, m - n), (0, 0))).T[None]).cuda(); z = s.m.decode(s.m.encode(x).latent_dist.mode()).sample[0].T.cpu().numpy(); return z[8192:8192 + n]


def rms(y): return np.sqrt((y ** 2).mean() + 1e-12)


if __name__ == "__main__":
    (OL / "clips").mkdir(parents=True, exist_ok=True); assert not (OL / "key.json").exists(), "key exists: the test may already be running, do not rebuild"
    rows = json.loads((OUTC / "rows.json").read_text()); TB = json.loads((ROOT / "outputs/true_beats_dev.json").read_text()); demo = {p.name for p in DEMO.iterdir() if p.is_dir()}; I = {x["id"]: x for x in json.loads((K.DST / "index.json").read_text())["items"]}; DS = {I[d]["song"] for d in demo}
    lev = {r["id"]: r["db"] for r in rows if r["cand"] == "original"}; art = lambda i: I[i]["song"].split(" - ")[0]; rng = np.random.default_rng(20261213); pool = [i for i in lev if I[i]["song"] not in DS and abs(lev[i]) < 4]; print("pool", len(pool)); rng.shuffle(pool); L, A_ = [], {I[d]["song"].split(" - ")[0] for d in demo}
    for i in pool:
        if art(i) not in A_: L.append(i); A_.add(art(i))
    others = L[13:]; L = L[:13]; print(len(L), "songs;", len(others), "left for the attention check"); key = {}; chk = []; V_ = VAE(); snr = []
    for j, i in enumerate(L):
        org = sf.read(K.DST / "items" / i / "backing.flac", dtype="float32")[0]; g, _ = song_grid(TB[i]); bd, info = band8(org, org[:a], org[b:], g, []); ctx = rms(np.concatenate([org[:a], org[b:]])); m = sf.read(OUTC / "fills" / f"{i}.flac", dtype="float32")[0][a:b]; o2 = sf.read(K.DST / "items" / others[j % len(others)] / "backing.flac", dtype="float32")[0][a:b]
        G = dict(original=org[a:b], copy_bars=bd, model_fill=m, other_song=o2); s0, s1 = int((START - CTX) * SR), int((END + CTX) * SR); codes = {}
        for c in CONDS:
            z = G[c]; gain = 1. if c == "original" else float(np.clip(ctx / rms(z), 10 ** (-6 / 20), 10 ** (6 / 20)))   # all fakes at the level of the surrounding music
            y = org if c == "original" else seam(z * gain, org); y = y[s0:s1]; y2 = V_(y); snr.append(10 * np.log10((y ** 2).sum() / ((y - y2) ** 2).sum())); y = y2; codes[c] = (secrets.token_hex(4), y, gain)
        pk = max(np.abs(y).max() for _, y, _ in codes.values()); ref = rms(org[s0:s1]); g0 = min(.95 / pk, .1 / ref); f = int(.05 * SR)
        for c, (h, y, gain) in codes.items():
            y = y * g0; y[:f] *= np.linspace(0, 1, f)[:, None]; y[-f:] *= np.linspace(1, 0, f)[:, None]; sf.write(OL / "clips" / f"{h}.flac", y, SR); key[h] = dict(item=i, cond=c, song=j, practice=j == 12)
            q = int(CTX * SR); d = lambda t: 20 * np.log10(rms(y[t:t + SR]) / rms(y[t - SR:t])); chk.append((c, d(q), d(len(y) - q), 20 * np.log10(gain)))
        print(j, i, info.get("pre"), info.get("post"), flush=True)
    (OL / "key.json").write_text(json.dumps(key, indent=1))
    print("codec round-trip SNR dB", np.percentile(snr, [0, 50, 100]).round(1))
    for c in CONDS: z = np.array([x[1:] for x in chk if x[0] == c]); print(c, "level step in/out dB (mean |.|)", np.abs(z[:, :2]).mean(0).round(1), "gain", z[:, 2].mean().round(1))
