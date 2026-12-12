"""Real-hum test: 200 HumTrans hums, each paired with one of the 7 example songs (chords analysed
outside the gap only). Reference key of each melody = key of the COMPLETE song melody, from all
label-MIDI segments of that song, kept only where two profile methods agree. Not human-checked."""
import zipfile, io, pretty_midi, json
from key_choice_auto import *
from pilot_notes_text import hum_to_notes
from plan_chords import analyse_context, SONGS, OUT, START, END, GAP
S, lam, w = stats(); keys = json.loads((ROOT / "data/humtrans/subset_keys.json").read_text())
cf = ROOT / "data/humtrans/crepe_notes.json"; N = json.loads(cf.read_text()) if cf.exists() else {}
for j, k in enumerate(keys):
    if k not in N:
        N[k] = hum_to_notes(k)
        if j % 20 == 0: cf.write_text(json.dumps(N)); print("crepe", j, flush=True)
cf.write_text(json.dumps(N))
Z = zipfile.ZipFile(ROOT / "data/humtrans/all_midi.zip"); names = [n for n in Z.namelist() if n.endswith(".mid")]


def full_hist(k):  # every segment by the same singer, repetition 1, in that singer's label transposition
    s, song = k.split("_")[:2]; h = np.zeros(12)
    for n in names:
        b = n.split("/")[-1].split("_")
        if b[0] == s and b[1] == song and b[3].startswith("1"):
            for x in pretty_midi.PrettyMIDI(io.BytesIO(Z.read(n))).instruments[0].notes: h[x.pitch % 12] += min(x.end - x.start, 2)
    return h


def ctx_beats(song):
    c = analyse_context(str(song), OUT / f"ctx_{Path(song).stem}.json"); B = np.array(c["beats"]); per = np.median(np.diff(B[B < START]))
    def seq(a, b): 
        t = np.arange(a, b, per) + per / 2; r = np.full(len(t), -1)
        for s, e, i in c["chords"]: r[(t >= s) & (t < e)] = i
        return r
    return seq(START % per, START), seq(END, 47.5), per


if __name__ != "__main__": keys = []
rows = []; C = {s: ctx_beats(s) for s in SONGS}
for s in SONGS: p, q, per = C[s]; print(s.stem, "context key:", [(list(PC)[k[0]], "min" if k[1] else "maj", round(float(np.exp(l)), 2)) for l, k in key_post(S, p, q, 2)])
for j, k in enumerate(keys):
    h = full_hist(k); K = [(t, m) for m in (0, 1) for t in range(12)]
    a = relmaj(K[int(np.argmax([h @ np.roll(S["pr"][m], t) for t, m in K]))]); b = relmaj(K[int(np.argmax([np.corrcoef(h, np.roll(KK[m], t))[0, 1] for t, m in K]))])
    song = SONGS[j % len(SONGS)]; p, q, per = C[song]; G = int(round(GAP / per)); ck = key_post(S, p, q, 1)[0][1]
    for src, nt in (("hum", N[k]), ("label", None)):
        if nt is None:
            x = pretty_midi.PrettyMIDI(str(ROOT / f"data/humtrans/midi/{k}.mid")).instruments[0].notes; t0, t1 = min(n.start for n in x), max(n.end for n in x)
            nt = [((n.start - t0) / (t1 - t0), (n.end - t0) / (t1 - t0), n.pitch) for n in x]
        f = auto_scores(weights([(u * G, v * G, y) for u, v, y in nt], G), S, p, q, lam, w); truth = (relmaj(ck) - a) % 12
        rows.append(dict(hum=k, song=song.stem, src=src, agree=a == b, **{m: bool(SHIFTS[int(np.argmax(v))] % 12 == truth) for m, v in f.items()}))
if keys: (OUT / "key_choice_hum.json").write_text(json.dumps(rows))
M = ["hist_auto", "pc_auto", "hmm_auto", "combo_auto"]
for src in (("hum", "label") if keys else ()):
    for nm, sel in (("reference agreed", lambda r: r["agree"]), ("all", lambda r: True)):
        r = [x for x in rows if x["src"] == src and sel(x)]; print(f"{src:6s}{nm:18s} n={len(r):3d} " + "  ".join(f"{m} {np.mean([x[m] for x in r]):.3f}" for m in M))
