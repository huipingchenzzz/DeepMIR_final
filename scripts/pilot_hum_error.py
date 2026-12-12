"""Where does the hum error come from? CREPE pitch of the raw hum vs label MIDI (no generation).
Prints accuracy under progressively corrected references, plus input-level score of a simple
hum -> f0 -> tuning-offset -> semitone (-> scale) conversion in the song key."""
import sys, json, numpy as np, librosa, torch, torchcrepe, pretty_midi
sys.path.insert(0, "/home/md-531-3080/Desktop/DeepMIR_final/scripts")
from pilot_hum_vs_midi import *
from scipy.ndimage import median_filter
H = []
print("item hum                 offset_st |dev|med  | frame acc (pitch class, oracle transposition): linear, +lag, +DTW | song-key snap: own shift, oracle shift")
for i in range(N_ITEMS):
    m = json.loads((OUT/f"item{i:02d}"/"meta.json").read_text()); hk = m["hum"]
    y = librosa.load(ROOT/f"data/humtrans/wav/{hk}.wav", sr=16000)[0]
    f0, per = torchcrepe.predict(torch.tensor(y)[None], 16000, hop_length=160, fmin=50, fmax=1000, model="full", return_periodicity=True, batch_size=1024, device="cuda")
    f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy(); v = per > 0.5; vi = np.flatnonzero(v)
    x = librosa.hz_to_midi(f0)[vi[0]:vi[-1]+1]; vv = v[vi[0]:vi[-1]+1]; n = len(x)
    ref = np.full(n, np.nan)      # song-key label notes on the hum's own frame grid (linear map, as in pilot)
    for s, e, p in m["ref_notes"]: ref[int((s-START)/GAP*n):int((e-START)/GAP*n)] = p - m["midi_shift"]
    def wrap(d): return (d+6) % 12 - 6
    ok = vv & ~np.isnan(ref)
    # oracle constant offset (semitones, real-valued): maximise frames within 0.5 st
    offs = np.arange(-6, 6, .1)
    def acc(r, mask, o): return np.mean(np.abs(wrap(x[mask]-o-r[mask])) < .5)
    o = max(offs, key=lambda q: acc(ref, ok, q)); lin = acc(ref, ok, o)
    best = (lin, 0, o)
    for lag in range(-60, 61, 2):
        r = np.full(n, np.nan)
        if lag >= 0: r[lag:] = ref[:n-lag]
        else: r[:lag] = ref[-lag:]
        k = vv & ~np.isnan(r)
        for q in offs[::2]:
            a = acc(r, k, q)
            if a > best[0]: best = (a, lag, q)
    o = best[2]
    xs, rs = x[vv]-o, ref[~np.isnan(ref)]
    D = np.abs(wrap(xs[:, None]-rs[None])).clip(max=3)
    band = np.abs(np.arange(len(xs))[:, None]/len(xs)-np.arange(len(rs))[None]/len(rs)) > .06; D = D+band*1e3
    _, wp = librosa.sequence.dtw(C=D, step_sizes_sigma=np.array([[1,1],[1,2],[2,1]]))
    dev = np.abs(wrap(xs[wp[:,0]]-rs[wp[:,1]])); dt = np.mean(dev < .5)
    # simple automatic fix: estimate tuning offset (no oracle), median filter, round, shift to song key
    frac = np.angle(np.exp(2j*np.pi*x[vv]).mean())/(2*np.pi)
    q = np.round(median_filter(x-frac, 15))
    good = vv & ~np.isnan(ref); tgt = ref+m["midi_shift"]
    own = np.mean((q[good]+m["hum_shift"]-tgt[good]) % 12 == 0)
    orc = max(np.mean((q[good]+s-tgt[good]) % 12 == 0) for s in range(12))
    H.append((lin, best[0], dt, own, orc))
    print(f"{i} {hk:20s} {o:+.1f}  {np.median(dev):.2f} | {lin:.2f} {best[0]:.2f} (lag {best[1]*.01:+.2f}s) {dt:.2f} | {own:.2f} {orc:.2f}")
print("mean", np.round(np.mean(H, 0), 3))
