"""Plan chords for the removed span from the surrounding music + the new melody.
Never looks inside the gap: beats and chords are analysed on the two context pieces separately.
Viterbi over 24 maj/min triads, one chord per unit (2 or 4 beats):
  emission   = melody notes fitting the chord + how often the context uses the chord + diatonic bonus
  transition = context chord bigrams (smoothed) + fifth motion; ends tied to the chords at both seams
"""
import sys
sys.path.insert(0, "/home/md-531-3080/Desktop/DeepMIR_final/scripts")
from pilot_hum_vs_midi import *
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
TRIAD = [[(r + k) % 12 for k in ((0, 4, 7) if q == 0 else (0, 3, 7))] for q in (0, 1) for r in range(12)]
CNAME = [NAMES[r] + ("" if q == 0 else "m") for q in (0, 1) for r in range(12)]
SCALE = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}


def analyse_context(song, cache):
    if cache.exists(): return json.loads(cache.read_text())
    from beat_this.inference import Audio2Beats
    from madmom.features.chords import CNNChordFeatureProcessor, CRFChordRecognitionProcessor
    y = librosa.load(song, sr=SR, mono=True)[0]
    a2b = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False)
    feat, crf = CNNChordFeatureProcessor(), CRFChordRecognitionProcessor()
    out = {"beats": [], "downbeats": [], "chords": []}
    for t0, seg in ((0.0, y[:int(START * SR)]), (END, y[int(END * SR):])):
        b, db = a2b(seg, SR)
        out["beats"] += [float(x + t0) for x in b]; out["downbeats"] += [float(x + t0) for x in db]
        tmp = cache.with_suffix(".tmp.wav"); sf.write(tmp, seg, SR)
        for s, e, lab in crf(feat(str(tmp))):
            lab = str(lab)
            if lab != "N":
                r, q = lab.split(":"); r = librosa.note_to_midi(r + "0") % 12
                out["chords"].append([float(s + t0), float(e + t0), int(r + (12 if q == "min" else 0))])
        tmp.unlink()
    cache.write_text(json.dumps(out)); return out


def plan(ctx, key, notes):
    """notes: (start, end, midi) in song time. Returns [(start, end, chord_id)], unit info."""
    B = np.array(ctx["beats"]); D = np.array(ctx["downbeats"])
    pre, post = B[B < START], B[B >= END]
    per = float(np.median(np.diff(pre)))
    # bridge the gap with a whole number of beats so the grid meets the beat after the gap
    k = max(1, round((post[0] - pre[-1]) / per)); grid = pre[-1] + np.arange(0, k + 9) * (post[0] - pre[-1]) / k
    dpre = D[D < START]
    bpb = int(np.clip(np.median(np.round(np.diff(dpre) / per)), 2, 6)) if len(dpre) > 2 else 4
    since = int(round((pre[-1] - dpre[-1]) / per)) % bpb if len(dpre) else 0
    ch = ctx["chords"]; dur = np.median([e - s for s, e, _ in ch]) / per if ch else 4
    unit = max(1, bpb // 2) if dur < 0.75 * bpb else bpb
    cuts = [START] + [float(t) for j, t in enumerate(grid) if (since + j) % unit == 0 and START + .3 < t < END - .3] + [END]
    hist = np.full(24, .3); tr = np.full((24, 24), .15)
    for s, e, c in ch: hist[c] += e - s
    for (s, e, a), (s2, e2, b) in zip(ch, ch[1:]):
        if s2 - e < 1: tr[a, b] += 1
    for a in range(24):
        for b in range(24):
            if (b % 12 - a % 12) % 12 in (5, 7): tr[a, b] += .15
        tr[a, a] += .3
    ltr = np.log(tr / tr.sum(1, keepdims=True)); lh = np.log(hist / hist.sum())
    sc = {(int(key[0]) + x) % 12 for x in SCALE[key[1]]}
    dia = np.array([sum(p in sc for p in t) == 3 for t in TRIAD]) * 1.0
    E = np.zeros((len(cuts) - 1, 24))
    for u, (a, b) in enumerate(zip(cuts, cuts[1:])):
        w = np.zeros(12)
        for s, e, p in notes: w[int(p) % 12] += max(0, min(b, e) - max(a, s))
        w /= max(w.sum(), 1e-6)
        E[u] = [5 * w[t].sum() for t in TRIAD]
    E += .5 * lh + 1.5 * dia
    prev = [c for s, e, c in ch if s < START]; nxt = [c for s, e, c in ch if s >= END]
    V = E[0] + (ltr[prev[-1]] if prev else 0); bp = []
    for u in range(1, len(E)):
        M = V[:, None] + ltr; bp.append(M.argmax(0)); V = M.max(0) + E[u]
    if nxt: V = V + ltr[:, nxt[0]]
    path = [int(V.argmax())]
    for b in reversed(bp): path.append(int(b[path[-1]]))
    path = path[::-1]
    return [(a, b, c) for a, b, c in zip(cuts, cuts[1:], path)], dict(period=per, bpb=bpb, unit=unit)


if __name__ == "__main__":
    for i in range(N_ITEMS):
        d = OUT / f"item{i:02d}"; m = json.loads((d / "meta.json").read_text())
        ctx = analyse_context(m["song"], OUT / f"ctx_{Path(m['song']).stem}.json")
        pl, info = plan(ctx, m["ctx_key"], m["ref_notes"])
        seq = lambda sel: " ".join(CNAME[c] for s, e, c in ctx["chords"] if sel(s))
        print(f"{i} {Path(m['song']).stem} key={NAMES[int(m['ctx_key'][0])]} {m['ctx_key'][1]} {60/info['period']:.0f}bpm {info['bpb']}/bar unit={info['unit']}")
        print("   before:", seq(lambda s: s < START), "| PLAN:", " ".join(CNAME[c] for *_, c in pl), "| after:", seq(lambda s: s >= END)[:40])
