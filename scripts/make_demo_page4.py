"""demo_v4.html (same 5 songs) and demo_v4_all20.html. Audio embedded; local use only."""
import make_demo_page2 as M
from make_demo_page2 import *
def page4(ids, name, title, note, full):
    out = ""
    for i in ids:
        d = O / "demo20" / i; n = O / "v8" / i; o = O / "v7" / i
        L = [("① 挖空的伴奏", d / "hole.mp3", 1), ("② 輸入的哼唱（模擬）", d / "hum.flac", 0)] + ([("③ 上次的鋼琴版（對照）", o / "v7_piano.mp3", 1)] if full else []) + [("④ 這次：完整樂團＋鋼琴旋律", n / "v8_piano.mp3", 1), ("⑤ 這次：完整樂團＋長笛旋律", n / "v8_flute.mp3", 1), ("⑥ 原曲伴奏（參考）", d / "original.mp3", 1)]
        out += f"<section><h2>{html.escape(I[i]['song'])}</h2>" + "".join(f'<div class="r{" n" if "這次" in t else ""}"><span>{t}</span><audio controls preload=metadata src="{uri(p, c)}"></audio></div>' for t, p, c in L) + "</section>"
    (O / name).write_text(f'<!doctype html><html lang=zh-Hant><meta charset=utf-8><meta name=viewport content="width=device-width"><title>{title}</title><style>{css}</style><h1>{title}</h1><p>每段 24 秒：<b>第 4–20 秒是補上的</b>，前後都是原曲。旋律由模型依哼唱生成；鼓、低音、和聲由前後段落延續。全部使用正確的調，並假設使用者跟著節拍哼唱；拍點時間讀自原曲被換掉的那一段。</p><p>{note}音檔來自 MUSDB18，僅供非商業研究，請勿公開上傳。</p>{out}'); print(name, len(ids), round((O / name).stat().st_size / 1e6, 1), "MB")
if __name__ == "__main__":
    page4(FIVE, "demo_v4.html", "哼唱補全 Demo 第 4 版（5 首）", "歌曲與前幾次相同，方便比較。", True); page4(ALL, "demo_v4_all20.html", "哼唱補全 Demo 第 4 版（隨機 20 首，未挑選）", "", False)
