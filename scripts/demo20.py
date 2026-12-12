"""20 randomly drawn MUSDB dev songs through the full chain, top-3 keys each, plus a local listening page.
hum.flac -> CREPE notes -> key ranking (pc_auto) -> chords planned from context -> melody+bass slots -> inpaint
-> original audio pasted back outside the gap (100 ms crossfades).
Versions: naive (raw hum fed directly), key1..key3, keytrue (only if the true key is not in the top 3)."""
import html, shutil
from pilot_balance import *            # slots, lay, plan, measure, synth, ...
import musdb_key_eval as K
DEMO = ROOT / "outputs/demo20"; N = 20


def pick():
    I = [x for x in json.loads((K.DST / "index.json").read_text())["items"] if x["split"] == "dev"]; rng = np.random.default_rng(2026)
    songs = rng.choice(sorted({x["song"] for x in I}), N, replace=False); return [rng.choice([x for x in I if x["song"] == s]) for s in songs]


def fix_beats(c):
    c = dict(c); B = np.array(c["beats"]); pre, post = B[B < START], B[B >= END]
    per = float(np.median(np.diff(pre))) if len(pre) > 3 else float(np.median(np.diff(post))) if len(post) > 3 else .5
    if len(pre) < 4: c["beats"] = list(np.arange(START - 8 * per, START, per)) + list(post); c["downbeats"] = [x for x in c["downbeats"] if x >= END]
    if len(post) < 1: c["beats"] = list(c["beats"]) + [END + per / 2]
    return c


def versions(it):
    c = fix_beats(K.analyse(it["id"])); sc = K.scores(it, c, H.S, H.lam, H.w)["pc_auto"]; order = [SHIFTS[j] for j in np.argsort(-sc)]
    B = np.array(c["beats"]); per = float(np.median(np.diff(B[B < START])))
    seq = lambda a, b: np.array([next((i for s, e, i in c["chords"] if s <= t < e), -1) for t in np.arange(a, b, per) + per / 2])
    ck = key_post(H.S, seq(0, START), seq(END, 47.5), 1)[0][1]; ts = it["true_shift"]; V = {}
    todo = [(f"key{k + 1}", s) for k, s in enumerate(order[:3])]
    if all((s - ts) % 12 for _, s in todo): todo.append(("keytrue", ts))
    for name, s in todo:
        nt = [(START + a, START + min(b, GAP), p + s) for a, b, p in it["hum_notes"] if a < GAP - .05]
        o = octave_shift(np.median([p for *_, p in nt])); nt = [(a, b, p + o) for a, b, p in nt]
        ch, _ = plan(c, (ck[0], "minor" if ck[1] else "major"), nt)
        V[name] = dict(shift=int(s), right=bool((s - ts) % 12 == 0), notes=nt, chords=ch, slots=lay(nt, ch, "bass"))
    return V, (ck[0], "minor" if ck[1] else "major")


def paste(gen, org):
    n = min(len(gen), len(org)); gen, org = gen[:n], org[:n]; a, b, f = int(START * SR), int(END * SR), SR // 10
    ctx = np.r_[0:a, b:n]; gen = gen * np.clip(np.sqrt((org[ctx] ** 2).mean() / ((gen[ctx] ** 2).mean() + 1e-9)), .25, 4)
    w = np.zeros(n); w[a:b] = 1; r = np.linspace(0, 1, f); w[a:a + f] = r; w[b - f:b] = r[::-1]; w = w[:, None]
    return gen * w + org * (1 - w)


def perc(y):
    s = y[int(START * SR):int(END * SR)]; return float((librosa.effects.percussive(s, margin=2) ** 2).sum() / (s ** 2).sum())


if __name__ == "__main__":
    DEMO.mkdir(parents=True, exist_ok=True); items = pick(); work = []
    for it in items:
        d = DEMO / it["id"]; d.mkdir(exist_ok=True); V, ck = versions(it); (d / "versions.json").write_text(json.dumps(dict(id=it["id"], key=ck, v={k: {q: x for q, x in v.items() if q != "slots"} for k, v in V.items()}), default=lambda o: o.item()))
        h = sf.read(K.DST / "items" / it["id"] / "hum.flac", dtype="float32")[0][:int(GAP * SR)]; y = np.zeros((int(TOTAL * SR), 2), np.float32); y[int(START * SR):int(START * SR) + len(h)] = h[:, None]; sf.write(d / "cond_naive.wav", y, SR)
        work.append((it, d, V, ck)); print("plan", it["id"], "true", it["true_shift"], {k: v["shift"] for k, v in V.items()}, flush=True)
    cwd = os.getcwd(); os.chdir(REPO); sys.path.insert(0, REPO)
    import MuseControlLite_setup as S
    from config_inference import get_config
    cfg = get_config(); cfg.update({"condition_type": ["melody_stereo", "audio"], "audio_mask_start_seconds": START, "audio_mask_end_seconds": END, "show_result_and_plt": False})
    jobs = [(it, d, k, V) for it, d, V, _ in work for k in ["naive", *V] if not (d / f"raw_{k}.flac").exists()]; print(len(jobs), "clips", flush=True)
    if jobs:
        ex, ckp = S.initialize_condition_extractors(cfg); pipe = S.setup_MuseControlLite(cfg, torch.float16, ckp).to("cuda"); pipe.set_progress_bar_config(disable=True); orig = S.compute_melody_v2
        with torch.no_grad():
            for it, d, k, V in jobs:
                arr = orig(str(d / "cond_naive.wav")) if k == "naive" else V[k]["slots"]; S.compute_melody_v2 = lambda _p, a=arr: a
                cond, ca = S.process_musical_conditions(cfg, str(K.DST / "items" / it["id"] / "backing.flac"), ex, str(d), 0, torch.float16, pipe)
                w = pipe(extracted_condition=cond, extracted_condition_audio=ca, prompt="", negative_prompt="", num_inference_steps=cfg["denoise_step"], guidance_scale_text=cfg["guidance_scale_text"], guidance_scale_con=cfg["guidance_scale_con"],
                         guidance_scale_audio=cfg["guidance_scale_audio"], num_waveforms_per_prompt=1, audio_end_in_s=TOTAL, generator=torch.Generator().manual_seed(42)).audios
                sf.write(d / "tmp.flac", np.clip(w[0].T.float().cpu().numpy(), -1, 1), SR); (d / "tmp.flac").rename(d / f"raw_{k}.flac"); print("[gen]", it["id"], k, flush=True)
    os.chdir(cwd); rows = []; cards = []
    for it, d, V, ck in work:
        org = sf.read(K.DST / "items" / it["id"] / "backing.flac", dtype="float32")[0]; hole = org.copy(); hole[int(START * SR):int(END * SR)] = 0
        sf.write(d / "hole.mp3", hole, SR); sf.write(d / "original.mp3", org, SR); shutil.copy(K.DST / "items" / it["id"] / "hum.flac", d / "hum.flac")
        for k in ["original", "naive", *V]:
            y = org if k == "original" else paste(sf.read(d / f"raw_{k}.flac", dtype="float32")[0], org)
            if k != "original": sf.write(d / f"{k}.mp3", np.clip(y, -1, 1), SR)
            v = V.get(k) or V["key1"]; m = dict(ref_notes=v["notes"], ctx_key=ck); rows.append(dict(id=it["id"], ver=k, right=v["right"], perc=perc(y.mean(1)), **measure(y.mean(1), m), chord_fit=chord_fit(y.mean(1), v["chords"])))
        P = lambda f, t, seek=True: f'<div class=r><span>{t}</span><audio controls preload=none src="{it["id"]}/{f}{"#t=10" if seek else ""}"></audio></div>'
        cards.append(f'<section><h2>{html.escape(it["song"])}</h2>' + P("hole.mp3", "挖空的伴奏") + P("hum.flac", "模擬哼唱", False) + P("naive.mp3", "原始做法（直接餵哼唱）") +
                     "".join(P(f"{k}.mp3", {"key1": "第 1 名的調", "key2": "第 2 名的調", "key3": "第 3 名的調", "keytrue": "正確的調（不在前三名）"}[k] + (" ✓ 正確" if v["right"] and k != "keytrue" else "")) for k, v in V.items()) + P("original.mp3", "原曲伴奏（參考）") + "</section>")
    (DEMO / "index.html").write_text('<!doctype html><html lang=zh-Hant><meta charset=utf-8><meta name=viewport content="width=device-width"><title>哼唱補全試聽（20 首）</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;color:#222;background:#fafafa}section{background:#fff;border:1px solid #ddd;border-radius:8px;padding:1rem 1.2rem;margin:1rem 0}h2{font-size:1.1rem;margin:0 0 .6rem}.r{display:flex;gap:1rem;align-items:center;margin:.35rem 0;flex-wrap:wrap}.r span{flex:0 0 14rem}audio{flex:1;min-width:260px;height:36px}</style><h1>哼唱補全試聽（隨機 20 首）</h1><p>重新生成的是第 14–30 秒，播放會從第 10 秒開始。音檔來自 MUSDB18，僅供非商業研究使用，請勿公開上傳。</p>' + "".join(cards))
    (DEMO / "metrics.json").write_text(json.dumps(rows)); ks = ["mel", "mel_tol", "bass", "perc", "chord_fit", "timbre_db", "level_db"]
    print("\nRESULT        n" + "".join(f"{k:>14s}" for k in ks))
    for k in ["original", "naive", "key1", "key2", "key3", "keytrue"]:
        r = [x for x in rows if x["ver"] == k]
        if r: print(f"{k:10s}{len(r):4d}" + "".join(f"{np.mean([x[q] for x in r]):9.3f}±{np.std([x[q] for x in r]):.2f}" for q in ks))
    print("true key at rank 1/2/3:", [sum(V.get(f"key{j}", {}).get("right", False) for _, _, V, _ in work) for j in (1, 2, 3)], "of", len(work)); print("DONE")
