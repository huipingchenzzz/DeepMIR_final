"""Go/no-go pilot: does real humming hurt MuseControlLite melody-controlled inpainting?

For each (hum, song) pair the middle [14, 30] s of the song is regenerated with the
audio adapter keeping the context, and the melody adapter driven by one of:
  midi_key : HumTrans label MIDI, transposed into the song's key       (upper bound)
  midi_raw : label MIDI in its own key                                  (precise, key clash)
  hum_raw  : the real hum, no key correction                            (RQ1 baseline)
  hum_key  : the real hum, pitch-shifted into the song's key             (simplest fix)
Every condition gets the same octave normalisation (melody median moved into
[62, 74) MIDI) because the repo's melody metric high-passes below middle C.
The hum/MIDI is cropped to its sounding span and stretched to fill the 16 s gap.

Metrics on the regenerated span only:
  mel_acc      : repo-style one-hot chroma match against the *intended* melody
                 (label MIDI in the song's key), strict frames
  mel_acc_tol  : same, a match anywhere within +-100 ms counts
  key_match    : madmom key of the regenerated span == key of the context
  key_mirex    : MIREX weighted key score of span vs context
Stages are resumable: rerun the script and finished files are skipped.
"""
import json, os, sys, time
import numpy as np, librosa, soundfile as sf, torch, pretty_midi
from pathlib import Path
from scipy.ndimage import maximum_filter1d

ROOT = Path("/home/md-531-3080/Desktop/DeepMIR_final")
REPO = "/home/md-531-3080/Desktop/MuseControlLite"
OUT = ROOT / "outputs/pilot"
SR, TOTAL = 44100, 2097152 / 44100
START, END = 14.0, 30.0
GAP = END - START
HOP = 256
N_ITEMS = 10
CONDS = ["midi_key", "midi_raw", "hum_raw", "hum_key"]
SONGS = sorted(Path(REPO, "melody_condition_audio").glob("*.mp3"))

KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def parse_key(label):
    tonic, mode = label.split()
    return librosa.note_to_midi(tonic + "0") % 12, mode


def mirex(a, b):
    (ta, ma), (tb, mb) = a, b
    d = (tb - ta) % 12
    if (ta, ma) == (tb, mb): return 1.0
    if ma == mb and d in (5, 7): return 0.5
    if ma == "major" and mb == "minor" and d == 9: return 0.3
    if ma == "minor" and mb == "major" and d == 3: return 0.3
    if ta == tb: return 0.2
    return 0.0


def best_shift(hist, key):
    tonic, mode = key
    prof = np.roll(KK_MAJ if mode == "major" else KK_MIN, tonic)
    scores = {s: np.corrcoef(np.roll(hist, s), prof)[0, 1] for s in range(-6, 6)}
    return max(scores, key=scores.get)


def octave_shift(median_midi):
    k = 0
    while median_midi + 12 * k < 62: k += 1
    while median_midi + 12 * k >= 74: k -= 1
    return 12 * k


def synth(notes, n):
    """Harmonic tone synth for a list of (start_s, end_s, midi) placed in an n-sample track."""
    y = np.zeros(n, np.float32)
    for s, e, p in notes:
        a, b = int(s * SR), min(int(e * SR), n)
        if b <= a: continue
        t = np.arange(b - a) / SR
        f = librosa.midi_to_hz(p)
        tone = sum(w * np.sin(2 * np.pi * f * h * t) for h, w in ((1, 1.0), (2, 0.4), (3, 0.2)))
        env = np.minimum(1, np.minimum(t / 0.01, (t[-1] - t + 1e-9) / 0.02))
        y[a:b] += 0.25 * tone * env
    return y


def pick_hums():
    keys = json.loads((ROOT / "data/humtrans/subset_keys.json").read_text())
    picked, songs_used = [], set()
    for want in "FM" * N_ITEMS:
        for k in keys:
            song_id = k.split("_")[1]
            d = sf.info(ROOT / f"data/humtrans/wav/{k}.wav").duration
            if k[0] == want and song_id not in songs_used and 10 <= d <= 18:
                picked.append(k); songs_used.add(song_id); break
        if len(picked) == N_ITEMS: break
    return picked


# ---------------------------------------------------------------- stage 1: analysis + melody tracks
def prepare():
    import torchcrepe
    from madmom.features.key import CNNKeyRecognitionProcessor, key_prediction_to_label
    kp = CNNKeyRecognitionProcessor()
    n_total = int(TOTAL * SR)
    items = []
    for i, hk in enumerate(pick_hums()):
        song = SONGS[i % len(SONGS)]
        d = OUT / f"item{i:02d}"; d.mkdir(parents=True, exist_ok=True)
        meta_p = d / "meta.json"
        if meta_p.exists():
            items.append(json.loads(meta_p.read_text())); continue

        # context key: song with the gap cut out
        y_song, _ = librosa.load(song, sr=SR, mono=True)
        ctx = np.concatenate([y_song[: int(START * SR)], y_song[int(END * SR):]])
        sf.write(d / "context.wav", ctx, SR)
        ctx_key = parse_key(key_prediction_to_label(kp(str(d / "context.wav"))))

        # label MIDI: crop to sounding span, stretch to the gap
        pm = pretty_midi.PrettyMIDI(str(ROOT / f"data/humtrans/midi/{hk}.mid"))
        notes = sorted(pm.instruments[0].notes, key=lambda n: n.start)
        t0, t1 = notes[0].start, max(n.end for n in notes)
        scale = GAP / (t1 - t0)
        mnotes = [(START + (n.start - t0) * scale, START + (n.end - t0) * scale, n.pitch) for n in notes]
        mh = np.zeros(12)
        for s, e, p in mnotes: mh[p % 12] += e - s
        midi_shift = best_shift(mh, ctx_key)
        midi_oct = octave_shift(np.median([p for _, _, p in mnotes]))

        # hum: crepe pitch, sounding span, key shift
        yh, _ = librosa.load(ROOT / f"data/humtrans/wav/{hk}.wav", sr=SR, mono=True)
        y16 = librosa.resample(yh, orig_sr=SR, target_sr=16000)
        f0, per = torchcrepe.predict(torch.tensor(y16)[None], 16000, hop_length=160, fmin=50, fmax=1000,
                                     model="full", return_periodicity=True, batch_size=1024, device="cuda")
        f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy()
        v = per > 0.5
        hm = np.bincount(np.round(librosa.hz_to_midi(f0[v])).astype(int) % 12, weights=per[v], minlength=12)
        hum_shift = best_shift(hm, ctx_key)
        hum_oct = octave_shift(np.median(librosa.hz_to_midi(f0[v])))
        vi = np.flatnonzero(v)
        yh = yh[int(vi[0] * 0.01 * SR): int((vi[-1] + 1) * 0.01 * SR)]
        yh = librosa.effects.time_stretch(yh, rate=len(yh) / SR / GAP)

        def place(seg):
            tr = np.zeros(n_total, np.float32)
            seg = seg[: int(GAP * SR)]
            a = int(START * SR); tr[a: a + len(seg)] = seg
            tr /= max(1e-6, np.abs(tr).max()) / 0.5
            return np.stack([tr, tr], 1)

        tracks = {
            "midi_key": place(synth([(s, e, p + midi_shift + midi_oct) for s, e, p in mnotes], n_total)[int(START * SR):]),
            "midi_raw": place(synth([(s, e, p + midi_oct) for s, e, p in mnotes], n_total)[int(START * SR):]),
            "hum_raw": place(librosa.effects.pitch_shift(yh, sr=SR, n_steps=hum_oct) if hum_oct else yh),
            "hum_key": place(librosa.effects.pitch_shift(yh, sr=SR, n_steps=hum_oct + hum_shift)),
        }
        for c, tr in tracks.items():
            sf.write(d / f"cond_{c}.wav", tr, SR)
        meta = dict(item=i, hum=hk, song=str(song), ctx_key=list(map(str, ctx_key)),
                    midi_shift=int(midi_shift), hum_shift=int(hum_shift), midi_oct=midi_oct, hum_oct=int(hum_oct),
                    shift_agree=int(midi_shift) == int(hum_shift),
                    ref_notes=[(s, e, p + midi_shift) for s, e, p in mnotes])
        meta_p.write_text(json.dumps(meta))
        items.append(meta)
        print(f"[prep {i}] {hk} -> {song.name} ctx={ctx_key} midi_shift={midi_shift} hum_shift={hum_shift}", flush=True)
    return items


# ---------------------------------------------------------------- stage 2: generation
def generate(items):
    todo = [(m, c) for m in items for c in CONDS if not (OUT / f"item{m['item']:02d}" / f"gen_{c}.wav").exists()]
    if not todo:
        return
    cwd = os.getcwd(); os.chdir(REPO); sys.path.insert(0, REPO)
    import MuseControlLite_setup as S
    from config_inference import get_config
    cfg = get_config()
    cfg.update({"condition_type": ["melody_stereo", "audio"], "audio_mask_start_seconds": START,
                "audio_mask_end_seconds": END, "musical_attribute_mask_start_seconds": 0,
                "musical_attribute_mask_end_seconds": 0, "show_result_and_plt": False})
    t = time.time()
    ex, ck = S.initialize_condition_extractors(cfg)
    pipe = S.setup_MuseControlLite(cfg, torch.float16, ck).to("cuda")
    print(f"model load {time.time() - t:.0f}s", flush=True)
    orig_melody = S.compute_melody_v2
    with torch.no_grad():
        for m, c in todo:
            d = OUT / f"item{m['item']:02d}"
            S.compute_melody_v2 = lambda _p, mp=str(d / f"cond_{c}.wav"): orig_melody(mp)  # melody from our track
            t = time.time()
            cond, cond_a = S.process_musical_conditions(cfg, m["song"], ex, str(d), m["item"], torch.float16, pipe)
            wav = pipe(extracted_condition=cond, extracted_condition_audio=cond_a, prompt="", negative_prompt="",
                       num_inference_steps=cfg["denoise_step"], guidance_scale_text=cfg["guidance_scale_text"],
                       guidance_scale_con=cfg["guidance_scale_con"], guidance_scale_audio=cfg["guidance_scale_audio"],
                       num_waveforms_per_prompt=1, audio_end_in_s=TOTAL,
                       generator=torch.Generator().manual_seed(42)).audios
            sf.write(d / f"gen_{c}.wav", wav[0].T.float().cpu().numpy(), SR)
            print(f"[gen {m['item']} {c}] {time.time() - t:.1f}s", flush=True)
    S.compute_melody_v2 = orig_melody
    os.chdir(cwd)
    del pipe; torch.cuda.empty_cache()


# ---------------------------------------------------------------- stage 3: metrics
def evaluate(items):
    sys.path.insert(0, REPO)
    from utils.extract_conditions import extract_melody_one_hot
    from madmom.features.key import CNNKeyRecognitionProcessor, key_prediction_to_label
    kp = CNNKeyRecognitionProcessor()
    rows = []
    for m in items:
        d = OUT / f"item{m['item']:02d}"
        ctx_key = (int(m["ctx_key"][0]), m["ctx_key"][1])
        for c in CONDS:
            g = d / f"gen_{c}.wav"
            y, _ = librosa.load(g, sr=SR, mono=True)
            seg = y[int(START * SR): int(END * SR)]
            sf.write(d / f"seg_{c}.wav", seg, SR)
            gen_key = parse_key(key_prediction_to_label(kp(str(d / f"seg_{c}.wav"))))
            oh = extract_melody_one_hot(str(d / f"seg_{c}.wav"))  # (12, frames), hop 256
            nf = oh.shape[1]
            ref = np.full(nf, -1)
            for s, e, p in m["ref_notes"]:
                ref[int((s - START) * SR / HOP): int((e - START) * SR / HOP)] = int(p) % 12
            ref = ref[:nf]
            on = ref >= 0
            strict = oh[ref[on], np.flatnonzero(on)].mean()
            tol = maximum_filter1d(oh, size=2 * int(0.1 * SR / HOP) + 1, axis=1)
            loose = tol[ref[on], np.flatnonzero(on)].mean()
            rows.append(dict(item=m["item"], cond=c, mel_acc=float(strict), mel_acc_tol=float(loose),
                             key_match=float(gen_key == ctx_key), key_mirex=mirex(ctx_key, gen_key),
                             gen_key=f"{gen_key[0]} {gen_key[1]}"))
    (OUT / "results.json").write_text(json.dumps(rows, indent=1))
    print("\ncondition   mel_acc   mel_acc_tol   key_match   key_mirex   (mean ± sd over items)")
    for c in CONDS:
        r = [x for x in rows if x["cond"] == c]
        f = lambda k: f"{np.mean([x[k] for x in r]):.3f}±{np.std([x[k] for x in r]):.3f}"
        print(f"{c:10s}  {f('mel_acc')}  {f('mel_acc_tol')}   {f('key_match')}   {f('key_mirex')}")
    agree = np.mean([m["shift_agree"] for m in items])
    print(f"\nkey shift from hum == key shift from label MIDI: {agree:.0%} of items")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    items = prepare()
    generate(items)
    evaluate(items)
