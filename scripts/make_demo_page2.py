"""demo_v2.html (same 5 songs as the first demo) and demo_v2_all20.html (all random songs). Audio embedded; local use only."""
import json, html, io, base64, numpy as np, soundfile as sf
from pathlib import Path
O = Path("/home/md-531-3080/Desktop/DeepMIR_final/outputs"); A, B = 10, 34; I = {x["id"]: x for x in json.loads((O.parent / "data/musdb_eval/index.json").read_text())["items"]}
FIVE = ["alexander_ross_goodbye_bolero__248", "faces_on_film_waiting_for_ga__170", "actions_one_minute_smile__107", "leaf_wicked__137", "drumtracks_ghost_bitch__282"]; ALL = sorted(p.name for p in (O / "v6").iterdir() if p.is_dir())
def uri(p, cut=True):
    y, sr = sf.read(p, dtype="float32", always_2d=True); y = y[A * sr:B * sr] if cut else y; f = io.BytesIO(); sf.write(f, np.clip(y, -1, 1), sr, format="MP3"); return "data:audio/mpeg;base64," + base64.b64encode(f.getvalue()).decode()
css = (O / "demo20/index.html").read_text().split("<style>")[1].split("</style>")[0] + ".n span{font-weight:600}.r span{flex-basis:17rem}"
def page(ids, name, title, note, full):
    out = ""
    for i in ids:
        e = next(O / s / i for s in ("drums15", "drums5") if (O / s / i).exists()); d = O / "demo20" / i; n = O / "v6" / i
        L = [("① 挖空的伴奏", d / "hole.mp3", 1), ("② 輸入的哼唱（模擬）", d / "hum.flac", 0)] + ([("③ 上次的新版 A", e / "st_perc.mp3", 1), ("④ 上次的新版 B", e / "mu_perc.mp3", 1)] if full else []) + [("⑤ 這次：歌曲自己的鼓", n / "own_drums.mp3", 1), ("⑥ 這次：再加低音跟拍", n / "own_drums_pulse.mp3", 1), ("⑦ 原曲伴奏（參考）", d / "original.mp3", 1)]
        out += f"<section><h2>{html.escape(I[i]['song'])}</h2>" + "".join(f'<div class="r{" n" if "這次" in t else ""}"><span>{t}</span><audio controls preload=metadata src="{uri(p, c)}"></audio></div>' for t, p, c in L) + "</section>"
    (O / name).write_text(f'<!doctype html><html lang=zh-Hant><meta charset=utf-8><meta name=viewport content="width=device-width"><title>{title}</title><style>{css}</style><h1>{title}</h1><p>每段 24 秒：<b>第 4–20 秒是重新生成的</b>，前後都是原曲。全部使用正確的調。</p><p>{note}音檔來自 MUSDB18，僅供非商業研究，請勿公開上傳。</p>{out}'); print(name, len(ids), round((O / name).stat().st_size / 1e6, 1), "MB")
if __name__ == "__main__": page(FIVE, "demo_v2.html", "哼唱補全 Demo 第 2 版（5 首）", "歌曲與上次相同，方便比較。", True)
if __name__ == "__main__": page(ALL, "demo_v2_all20.html", "哼唱補全 Demo 第 2 版（隨機 20 首，未挑選）", "", False)
