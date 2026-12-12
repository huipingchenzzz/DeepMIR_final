"""One self-contained listening page (audio embedded, 10-34 s excerpts). Local use only: MUSDB18 audio."""
import json, html, io, base64, numpy as np, soundfile as sf
from pathlib import Path
O = Path("/home/md-531-3080/Desktop/DeepMIR_final/outputs"); SR = 44100; A, B = 10, 34
I = {x["id"]: x for x in json.loads((O.parent / "data/musdb_eval/index.json").read_text())["items"]}; C = []
for s in ("drums5", "drums15"):
    R = json.loads((O / s / "metrics.json").read_text())
    for i in dict.fromkeys(r["id"] for r in R):
        g = {r["ver"]: r for r in R if r["id"] == i}; v = json.loads((O / "demo20" / i / "versions.json").read_text())["v"]
        if v["key1"]["right"]: C.append((abs(g["mu_perc"]["perc_db"]) + abs(g["st_perc"]["perc_db"]), i, s, g))
C.sort(key=lambda c: c[0]); print(len(C), "songs with automatic key right;", "picked", [c[1] for c in C[:5]])
def uri(p, cut=True):
    y, sr = sf.read(p, dtype="float32", always_2d=True); y = y[A * sr:B * sr] if cut else y; f = io.BytesIO(); sf.write(f, np.clip(y, -1, 1), sr, format="MP3"); return "data:audio/mpeg;base64," + base64.b64encode(f.getvalue()).decode()
out = ""
for _, i, s, g in C[:5]:
    d, e = O / "demo20" / i, O / s / i
    L = [("① 挖空的伴奏", d / "hole.mp3", 1), ("② 輸入的哼唱（模擬）", d / "hum.flac", 0), ("③ 原始做法：直接餵哼唱", d / "naive.mp3", 1), ("④ 舊版：選調＋低音，沒有鼓", e / "st_bass.mp3", 1), ("⑤ 新版 A：加鼓的痕跡", e / "st_perc.mp3", 1), ("⑥ 新版 B：節奏控制＋鼓的痕跡", e / "mu_perc.mp3", 1), ("⑦ 原曲伴奏（參考）", d / "original.mp3", 1)]
    out += f"<section><h2>{html.escape(I[i]['song'])}</h2>" + "".join(f'<div class="r{" n" if "新版" in t else ""}"><span>{t}</span><audio controls preload=metadata src="{uri(p, c)}"></audio></div>' for t, p, c in L) + "</section>"
css = (O / "demo20/index.html").read_text().split("<style>")[1].split("</style>")[0] + ".n span{font-weight:600}.r span{flex-basis:17rem}"
(O / "demo.html").write_text(f'<!doctype html><html lang=zh-Hant><meta charset=utf-8><meta name=viewport content="width=device-width"><title>哼唱補全 Demo</title><style>{css}</style><h1>哼唱補全 Demo（5 首）</h1><p>每段 24 秒：前 4 秒是原曲，<b>第 4–20 秒是重新生成的</b>，最後 4 秒又回到原曲。哼唱只有 16 秒。</p><p>這 5 首是從 20 首隨機歌曲中，選自動選調正確、鼓量最接近原曲的，屬於較好的例子，不代表平均水準。音檔來自 MUSDB18，僅供非商業研究，請勿公開上傳。</p>{out}')
print(round((O / "demo.html").stat().st_size / 1e6, 1), "MB")
