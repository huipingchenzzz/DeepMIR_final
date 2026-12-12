"""Pilot 3: does putting context-planned bass/chord notes in the melody input restore accompaniment?
The melody encoder sees the top-4 CQT bins per frame per channel (bin = MIDI + 1) after a 261 Hz high-pass.
Stage 1, clean in-key melody (midi_key), empty prompt:
  song_own   : the song's own pitch content (positive control; sees the removed music)
  mk_bass    : slots = melody, melody+1, melody-1, bass        (bass only)
  mk_slots   : slots = melody, bass, two chord tones            (written directly)
  mk_audio   : melody + chord pad + bass synthesised, then encoded the normal way
Stage 2, CREPE notes with the hum's own key estimate: nk_slots, nk_audio.
Reference without accompaniment: gen_midi_key / gen_note_key from earlier pilots.
"""
from plan_chords import *
from pilot_notes_text import measure, hum_to_notes
CS = ["song_own", "mk_bass", "mk_slots", "mk_audio", "nk_slots", "nk_audio"]
BASES = {"midi_key": "gen_midi_key.wav", "note_key": "gen_note_key.wav"}
SLOT_T = 4097


def near(pc, lo):  # lowest MIDI note >= lo with pitch class pc
    return lo + (pc - lo) % 12


def voicing(c):
    t = TRIAD[c]; return near(t[0], 41), [near(p, 53) for p in t]      # bass F2-E3, chord F3-E4


def slots(mel, chords, mode):
    fr = lambda t: int(round(t * SR / 512)); c = np.tile(np.array([128, 127, 126, 125])[:, None], (1, SLOT_T))
    for s, e, ch in chords:
        b, tri = voicing(ch); c[:, fr(s):fr(e)] = np.array([b, *tri])[:, None] + 1    # melody rests: chord only
    for s, e, ch in chords:
        b, tri = voicing(ch); pcs = {p % 12: p for p in tri}
        for ms, me, p in mel:
            a, z = fr(max(s, ms)), fr(min(e, me))
            if z <= a: continue
            rest = [x for x in (tri[1], tri[2], tri[0]) if x % 12 != p % 12][:2]
            v = [p, p + 1, p - 1, b] if mode == "bass" else [p, b, *rest]
            c[:, a:z] = np.array(v)[:, None] + 1
    out = np.zeros((8, SLOT_T), np.int32); out[0::2] = c; out[1::2] = c
    return out


def arrange(mel, chords):
    n = int(TOTAL * SR); y = synth(mel, n)
    for s, e, ch in chords:
        b, tri = voicing(ch)
        y += 1.6 * synth([(s, e, b)], n) + .5 * synth([(s, e, p) for p in tri], n)
    y *= .5 / np.abs(y).max(); return np.stack([y, y], 1)


def build(items):
    for m in items:
        d = OUT / f"item{m['item']:02d}"; f = d / "plan.json"
        if f.exists(): continue
        ctx = analyse_context(m["song"], OUT / f"ctx_{Path(m['song']).stem}.json")
        mk = [(s, e, p + m["midi_oct"]) for s, e, p in m["ref_notes"]]
        nk = [(START + a * GAP, START + b * GAP, p + m["hum_shift"] + m["hum_oct"]) for a, b, p in hum_to_notes(m["hum"])]
        P = {}
        for k, mel in (("mk", mk), ("nk", nk)):
            ch, _ = plan(ctx, m["ctx_key"], mel); P[k] = dict(chords=ch, notes=mel)
            np.save(d / f"slots_{k}_slots.npy", slots(mel, ch, "chord"))
            sf.write(d / f"cond_{k}_audio.wav", arrange(mel, ch), SR)
        np.save(d / "slots_mk_bass.npy", slots(mk, P["mk"]["chords"], "bass"))
        f.write_text(json.dumps(P))


def generate3(items):
    todo = [(m, c) for c in CS for m in items if not (OUT / f"item{m['item']:02d}" / f"gen_{c}.wav").exists()
            and not (c == "song_own" and m["item"] >= len(SONGS))]
    print(len(todo), "clips", flush=True)
    if not todo: return
    cwd = os.getcwd(); os.chdir(REPO); sys.path.insert(0, REPO)
    import MuseControlLite_setup as S
    from config_inference import get_config
    cfg = get_config(); cfg.update({"condition_type": ["melody_stereo", "audio"], "audio_mask_start_seconds": START,
                                    "audio_mask_end_seconds": END, "show_result_and_plt": False})
    ex, ck = S.initialize_condition_extractors(cfg); pipe = S.setup_MuseControlLite(cfg, torch.float16, ck).to("cuda")
    pipe.set_progress_bar_config(disable=True); orig = S.compute_melody_v2
    with torch.no_grad():
        for m, c in todo:
            d = OUT / f"item{m['item']:02d}"; t = time.time()
            if c == "song_own": arr = orig(m["song"])
            elif (d / f"slots_{c}.npy").exists(): arr = np.load(d / f"slots_{c}.npy")
            else: arr = orig(str(d / f"cond_{c}.wav"))
            S.compute_melody_v2 = lambda _p, a=arr: a
            cond, ca = S.process_musical_conditions(cfg, m["song"], ex, str(d), m["item"], torch.float16, pipe)
            w = pipe(extracted_condition=cond, extracted_condition_audio=ca, prompt="", negative_prompt="",
                     num_inference_steps=cfg["denoise_step"], guidance_scale_text=cfg["guidance_scale_text"],
                     guidance_scale_con=cfg["guidance_scale_con"], guidance_scale_audio=cfg["guidance_scale_audio"],
                     num_waveforms_per_prompt=1, audio_end_in_s=TOTAL, generator=torch.Generator().manual_seed(42)).audios
            tmp = d / "tmp.wav"; sf.write(tmp, w[0].T.float().cpu().numpy(), SR); tmp.rename(d / f"gen_{c}.wav")
            print(f"[gen {m['item']} {c}] {time.time() - t:.1f}s", flush=True)
    os.chdir(cwd)


def chord_fit(y, chords):
    """energy share on planned chord tones below middle C (C2-B3); 0.25 = no relation to the plan"""
    C = np.abs(librosa.cqt(y, sr=SR, fmin=librosa.midi_to_hz(36), n_bins=24, hop_length=1024)) ** 2
    C = C[:12] + C[12:]; hit = tot = 0
    for s, e, c in chords:
        x = C[:, int(s * SR / 1024) + 4:int(e * SR / 1024) - 4].sum(1); hit += x[TRIAD[c]].sum(); tot += x.sum()
    return float(hit / tot)


def evaluate3(items):
    sys.path.insert(0, REPO); L = lambda p: librosa.load(p, sr=SR, mono=True)[0]; rows = []
    for m in items:
        d = OUT / f"item{m['item']:02d}"; P = json.loads((d / "plan.json").read_text())
        files = {"original": m["song"], **{k: d / v for k, v in BASES.items()}, **{c: d / f"gen_{c}.wav" for c in CS}}
        for c, f in files.items():
            if not Path(f).exists(): continue
            y = L(f); k = "nk" if c.startswith("n") else "mk"
            rows.append(dict(item=m["item"], cond=c, **measure(y, m), chord_fit=chord_fit(y, P[k]["chords"])))
    (OUT / "results_accomp.json").write_text(json.dumps(rows, indent=1))
    ks = ["mel", "mel_tol", "bass", "chord_fit", "timbre_db", "level_db"]
    print("\nRESULT    n" + "".join(f"{k:>14s}" for k in ks))
    for c in ["original", "song_own", "midi_key", "mk_bass", "mk_slots", "mk_audio", "note_key", "nk_slots", "nk_audio"]:
        r = [x for x in rows if x["cond"] == c]
        print(f"{c:9s}{len(r):2d}" + "".join(f"{np.mean([x[k] for x in r]):9.3f}±{np.std([x[k] for x in r]):.2f}" for k in ks))
    print("\nbass per item")
    for c in ["original", "song_own", "midi_key", "mk_bass", "mk_slots", "mk_audio", "nk_slots", "nk_audio"]:
        print(f"{c:9s}", [round(x["bass"], 2) for x in rows if x["cond"] == c])


if __name__ == "__main__":
    items = prepare(); build(items); generate3(items); evaluate3(items); print("DONE")
