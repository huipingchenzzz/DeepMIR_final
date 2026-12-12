"""Continue the song's OWN drums through the gap (context only), for mixing under the generated melody/bass.
separate(): demucs on the piece before and the piece after the gap, separately.
continue_drums(): snap downbeats to drum onsets, lay an even bar grid between the last downbeat before and the first
after the gap, fill the first half with a typical 4-bar phrase from before, the rest from after; every bar is placed
on the grid on its own, so timing never drifts."""
import subprocess, shutil, json
import numpy as np, librosa, soundfile as sf
from pathlib import Path
SR, START, END = 44100, 14.0, 30.0; DPY = "/home/md-531-3080/miniconda3/envs/demucs/bin/python"


def separate(org, out):
    """org: full song array (gap is never passed on). -> drums_pre, drums_post (cached)"""
    out = Path(out); fs = [out / "drums_pre.flac", out / "drums_post.flac"]
    if not all(f.exists() for f in fs):
        t = out / "sep"; t.mkdir(parents=True, exist_ok=True); sf.write(t / "pre.wav", org[:int(START * SR)], SR); sf.write(t / "post.wav", org[int(END * SR):], SR)
        subprocess.run([DPY, "-m", "demucs", "-d", "cpu", "-n", "htdemucs", "--two-stems", "drums", "-o", str(t), str(t / "pre.wav"), str(t / "post.wav")], check=True, capture_output=True, cwd=t)
        for k, f in zip(("pre", "post"), fs): sf.write(f, sf.read(t / "htdemucs" / k / "drums.wav", dtype="float32")[0], SR)
        shutil.rmtree(t)
    return [sf.read(f, dtype="float32")[0] for f in fs]


def onset(y, hop=128): return librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop, n_fft=1024, aggregate=np.median)


def snap_times(t, env, hop=128, w=.045):
    """move each time to the strongest drum onset within +-w s; keep it if nothing clear is there"""
    out = []; th = np.percentile(env, 80)
    for x in t:
        a, b = int(max(0, (x - w) * SR / hop)), int((x + w) * SR / hop) + 1
        out.append((a + int(env[a:b].argmax())) * hop / SR if b <= len(env) and b > a and env[a:b].max() > th else x)
    return np.array(out)


def bars_of(beats, downs, lo, hi):
    """downbeats inside [lo, hi), completed from beats if the tracker found too few"""
    b, d = beats[(beats >= lo) & (beats < hi)], downs[(downs >= lo) & (downs < hi)]
    if len(d) < 3 and len(b) >= 8: k = int(np.argmin(np.abs(b - d[0]))) % 4 if len(d) else 0; d = b[k::4]
    return d


def phrase(y, t, n_max=4):
    """candidate phrases of up to 4 whole bars -> the one whose onset pattern is most typical"""
    n = min(n_max, len(t) - 1)
    if n < 1: return None
    e = onset(y.mean(1)); f = []
    for a, b in zip(t, t[1:]): x = np.interp(np.linspace(a, b, 48, endpoint=False), np.arange(len(e)) * 128 / SR, e); f.append(x / (np.linalg.norm(x) + 1e-9))
    f = np.array(f); typ = (f @ f.T).mean(1); return n, typ


def continue_drums(pre, post, beats, downs):
    beats, downs = np.array(beats), np.array(downs); a0, b0 = int(START * SR), int(END * SR); N = a0 + (b0 - a0) + len(post)
    dp, dq = bars_of(beats, downs, 0, START), bars_of(beats, downs, END, 99) - END
    if len(dp) < 2 and len(dq) < 2: return None, {}
    ep, eq = onset(pre.mean(1)), onset(post.mean(1)); dp, dq = snap_times(dp, ep), snap_times(dq, eq)
    bar = float(np.median(np.r_[np.diff(dp), np.diff(dq)])); last = dp[-1] if len(dp) else START; first = dq[0] + END if len(dq) else END
    n = max(1, round((first - last) / bar)); g = last + np.arange(n + 1) * (first - last) / n
    P, Q = phrase(pre, dp), phrase(post, dq); lev = lambda y: float(np.sqrt((y ** 2).mean()))
    out = np.zeros((N, 2), np.float32); half = n if Q is None else 0 if P is None else (n + 1) // 2; f = SR // 100; lead = int(.02 * SR); use = []
    if P: np_, tp = P; cand = [len(dp) - 1 - np_ * (k + 1) for k in range((len(dp) - 1) // np_)]; sp = max(cand, key=lambda s: tp[s:s + np_].mean())
    if Q: nq, tq = Q; cand = [nq * k for k in range((len(dq) - 1) // nq)]; sq = max(cand, key=lambda s: tq[s:s + nq].mean())
    for j in range(n):
        y, s = (pre, dp[sp + j % np_]) if j < half else (post, dq[sq + (nq - 1 - (n - 1 - j) % nq)])
        use.append("pre" if j < half else "post"); L = int(round((g[j + 1] - g[j]) * SR)); s0 = int(s * SR) - lead; t0 = int(g[j] * SR) - lead
        z = np.zeros((L + f, 2), np.float32); i0 = max(0, s0); seg = y[i0:s0 + L + f]; z[i0 - s0:i0 - s0 + len(seg)] = seg
        r = np.linspace(0, 1, f)[:, None]; z[:f] *= r; z[-f:] *= r[::-1]; e = min(N, t0 + L + f); s1 = max(0, -t0); out[max(0, t0):e] += z[s1:e - t0]
    return out, dict(bars=n, bar=bar, sources=use, level_pre=lev(pre), level_post=lev(post))
