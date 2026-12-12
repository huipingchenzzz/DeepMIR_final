"""Pilot 4: bass/chord balance (clean melody), then the whole chain on real hums with the new key choice.
Layouts are top-4 slots, left | right channel:
  bass    mel mel+1 mel-1 bass | same                       (pilot 3 mk_bass)
  light   mel mel+1 mel-1 bass | mel mel+1 bass chord       one chord tone, right only
  one     mel mel+1 bass chord | same                       one chord tone, both
  mix2    audio mix: bass x0.5, chord x0.25                 softer version of mk_audio
Stage 2 (hums): new key choice (pc_auto), chords planned in that key; layouts bass / light / one + melody only.
"""
import pilot_accomp as A
from pilot_accomp import *
import key_choice_hum as H
from key_choice_auto import auto_scores, key_post, relmaj, SHIFTS, weights, KK
L4 = {"bass": ("mub", None), "light": ("ml", None), "one": ("11", None)}


def lay(mel, chords, kind):
    fr = lambda t: int(round(t * SR / 512)); o = slots(mel, chords, "bass")
    if kind == "bass": return o
    for s, e, ch in chords:
        b, tri = voicing(ch)
        for ms, me, p in mel:
            a, z = fr(max(s, ms)), fr(min(e, me))
            if z <= a: continue
            c = next(x for x in (tri[1], tri[2], tri[0]) if x % 12 != p % 12)
            for side in ((1,) if kind == "light" else (0, 1)): o[side::2, a:z] = np.array([p, p + 1, b, c])[:, None] + 1
    return o


def mix2(mel, chords):
    n = int(TOTAL * SR); y = synth(mel, n)
    for s, e, ch in chords:
        b, tri = voicing(ch); y += .5 * synth([(s, e, b)], n) + .25 * synth([(s, e, p) for p in tri], n)
    y *= .5 / np.abs(y).max(); return np.stack([y, y], 1)


def setup(items):
    new = []
    for m in items:
        d = OUT / f"item{m['item']:02d}"; P = json.loads((d / "plan.json").read_text()); mk = P["mk"]
        for k in ("light", "one"): np.save(d / f"slots_mk_{k}.npy", lay(mk["notes"], mk["chords"], k))
        sf.write(d / "cond_mk_mix2.wav", mix2(mk["notes"], mk["chords"]), SR)
        # new key choice: context key from chords, melody key from learned profile
        p, q, per = H.ctx_beats(next(s for s in SONGS if str(s) == m["song"])); G = int(round(GAP / per)); ck = key_post(H.S, p, q, 1)[0][1]
        raw = H.N[m["hum"]]; W = weights([(a * G, b * G, x) for a, b, x in raw], G)
        s = SHIFTS[int(np.argmax(auto_scores(W, H.S, p, q, H.lam, H.w)["pc_auto"]))]
        h = H.full_hist(m["hum"]); K = [(t, mo) for mo in (0, 1) for t in range(12)]
        r = (relmaj(ck) - relmaj(K[int(np.argmax([h @ np.roll(H.S["pr"][mo], t) for t, mo in K]))]) + 6) % 12 - 6
        nt = [(START + a * GAP, START + b * GAP, x + s + m["hum_oct"]) for a, b, x in raw]
        o = octave_shift(np.median([x for *_, x in nt])); nt = [(a, b, x + o) for a, b, x in nt]
        ctx = analyse_context(m["song"], OUT / f"ctx_{Path(m['song']).stem}.json"); ch, _ = plan(ctx, (ck[0], "minor" if ck[1] else "major"), nt)
        for k in ("bass", "light", "one"): np.save(d / f"slots_h2_{k}.npy", lay(nt, ch, k))
        y = synth(nt, int(TOTAL * SR)); sf.write(d / "cond_h2_mel.wav", np.stack([y, y], 1), SR)
        new.append(dict(new_shift=s, ref_shift=r, chords2=ch, old_ok=(m["hum_shift"] - r) % 12 == 0, new_ok=(s - r) % 12 == 0,
                        ref2=[(a, b, x - m["midi_shift"] + r) for a, b, x in m["ref_notes"]]))
        print(m["item"], "ctx key", ck, "| reference shift", r, "| old", m["hum_shift"], "| new", s, flush=True)
    return new


if __name__ == "__main__":
    items = prepare(); new = setup(items)
    A.CS = ["mk_light", "mk_one", "mk_mix2", "h2_mel", "h2_bass", "h2_light", "h2_one"]; generate3(items)
    sys.path.insert(0, REPO); L = lambda p: librosa.load(p, sr=SR, mono=True)[0]; rows = []
    for m, n in zip(items, new):
        d = OUT / f"item{m['item']:02d}"; P = json.loads((d / "plan.json").read_text()); m2 = dict(m, ref_notes=n["ref2"])
        for c in ["original", "midi_key", "mk_bass", "mk_light", "mk_one", "mk_mix2", "mk_audio"]:
            y = L(m["song"] if c == "original" else d / f"gen_{c}.wav"); rows.append(dict(item=m["item"], stage=1, cond=c, **measure(y, m), chord_fit=chord_fit(y, P["mk"]["chords"])))
        for c in ["hum_key", "note_key", "nk_audio", "h2_mel", "h2_bass", "h2_light", "h2_one"]:
            y = L(d / f"gen_{c}.wav"); rows.append(dict(item=m["item"], stage=2, cond=c, **measure(y, m2), chord_fit=chord_fit(y, n["chords2"])))
    (OUT / "results_balance.json").write_text(json.dumps(dict(rows=rows, keys=[{k: v for k, v in n.items() if k.endswith(("shift", "ok"))} for n in new]), default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    ks = ["mel", "mel_tol", "bass", "chord_fit", "timbre_db", "level_db"]
    print("\nRESULT key vs reference: old", sum(n["old_ok"] for n in new), "new", sum(n["new_ok"] for n in new), "of 10")
    for st in (1, 2):
        print(f"stage {st}   " + "".join(f"{k:>14s}" for k in ks))
        for c in dict.fromkeys(r["cond"] for r in rows if r["stage"] == st):
            r = [x for x in rows if x["cond"] == c and x["stage"] == st]
            print(f"{c:10s}" + "".join(f"{np.mean([x[k] for x in r]):9.3f}±{np.std([x[k] for x in r]):.2f}" for k in ks))
    print("DONE")
