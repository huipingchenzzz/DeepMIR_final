"""Is the near-perfect midi_key score real? Compare generated span with its conditioning track,
and decompose hum error (constant transposition / timing offset / remaining)."""
import sys, json, numpy as np, librosa, soundfile as sf
sys.path.insert(0, "/home/md-531-3080/Desktop/DeepMIR_final/scripts")
from pilot_hum_vs_midi import *
sys.path.insert(0, REPO)
from utils.extract_conditions import extract_melody_one_hot
a, b = int(START*SR), int(END*SR)
L = lambda p: librosa.load(p, sr=SR, mono=True)[0]
def xc(x, y, maxlag=4410):
    n = 2**21; c = np.fft.irfft(np.fft.rfft(x-x.mean(), n)*np.conj(np.fft.rfft(y-y.mean(), n)), n)
    c = np.r_[c[-maxlag:], c[:maxlag+1]]/(np.linalg.norm(x-x.mean())*np.linalg.norm(y-y.mean())+1e-9)
    return float(np.abs(c).max())
def flat(y): return float(librosa.feature.spectral_flatness(y=y+1e-9).mean())
def cent(y): return float(librosa.feature.spectral_centroid(y=y, sr=SR).mean())
def harm(y, m, shift):
    """share of energy within +-40 cents of the 3 synth partials of the intended note"""
    S = np.abs(librosa.stft(y, n_fft=8192, hop_length=1024))**2; f = librosa.fft_frequencies(sr=SR, n_fft=8192); r=[]
    for s, e, p in m["ref_notes"]:
        x = S[:, int((s-START)*SR/1024)+1:int((e-START)*SR/1024)]
        if x.shape[1] == 0: continue
        k = np.zeros(len(f), bool)
        for h in (1,2,3):
            f0 = librosa.midi_to_hz(p+shift)*h; k |= np.abs(1200*np.log2((f+1e-9)/f0)) < 60
        r.append(x[k].sum()/(x.sum()+1e-12))
    return float(np.mean(r))
print("item cond      |xcorr gen,cond|  ctx xcorr gen,song  rms_gen rms_song  centroid gen/cond/song  partial-energy gen/cond")
for i in range(N_ITEMS):
    d = OUT/f"item{i:02d}"; m = json.loads((d/"meta.json").read_text()); song = L(m["song"])
    for c in ("midi_key", "hum_key"):
        g, k = L(d/f"gen_{c}.wav"), L(d/f"cond_{c}.wav")
        G, K, O = g[a:b], k[a:b], song[a:b]
        print(f"{i} {c:9s} {xc(G,K):.3f}   {xc(g[:a],song[:a]):.3f}   {G.std():.3f} {O.std():.3f}   {cent(G):.0f}/{cent(K):.0f}/{cent(O):.0f}   {harm(G,m,m['midi_oct']):.2f}/{harm(K,m,m['midi_oct']):.2f}")
print("\nhum_key: strict acc of input and output after best rotation and best global lag (+-1 s)")
def dec(p, m):
    sf.write("/tmp/claude-1000/s/729959355507/scratchpad/x.wav", L(p)[a:b], SR)
    oh = extract_melody_one_hot("/tmp/claude-1000/s/729959355507/scratchpad/x.wav"); nf = oh.shape[1]; ref = np.full(nf,-1)
    for s,e,q in m["ref_notes"]: ref[int((s-START)*SR/HOP):int((e-START)*SR/HOP)] = int(q)%12
    pc = oh.argmax(0); act = oh.max(0) > 0
    def ac(rot, lag):
        r = np.roll(ref, lag); on = r >= 0
        return float(((pc[on]+rot)%12 == r[on])[...].astype(float).dot(act[on])/on.sum())
    base = ac(0,0); rot = max((ac(r,0),r) for r in range(12))
    lags = range(-172,173,6); both = max((ac(r,l),r,l*HOP/SR) for r in range(12) for l in lags)
    return base, rot, both
for i in range(N_ITEMS):
    d = OUT/f"item{i:02d}"; m = json.loads((d/"meta.json").read_text())
    for kind in ("cond","gen"):
        x,y,z = dec(d/f"{kind}_hum_key.wav", m)
        print(f"{i} {kind:4s} as-is {x:.2f} | best rot {y[0]:.2f} (+{y[1]}) | +lag {z[0]:.2f} (+{z[1]}, {z[2]:+.2f}s) agree={m['shift_agree']} {m['hum']}")
