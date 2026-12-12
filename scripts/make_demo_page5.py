"""demo_v5.html: tune-follows-hum version. Local use only (MUSDB audio)."""
from make_demo_page2 import *
def page5(ids, name, title):
    out = ""
    for i in ids:
        d, n, o = O / "demo20" / i, O / "v9" / i, O / "v8" / i
        L = [("① 哼唱（已轉成這首歌的調和速度）", n / "hum_aligned.mp3", 1), ("② 這次的長笛：單獨聽旋律", n / "solo_flute.mp3", 1), ("③ 這次的鋼琴：單獨聽旋律", n / "solo_piano.mp3", 1), ("④ 這次：樂團＋長笛", n / "v9_flute.mp3", 1), ("⑤ 這次：樂團＋鋼琴", n / "v9_piano.mp3", 1), ("⑥ 上次：樂團＋鋼琴（對照）", o / "v8_piano.mp3", 1), ("⑦ 原曲伴奏（參考）", d / "original.mp3", 1)]
        out += f"<section><h2>{html.escape(I[i]['song'])}</h2>" + "".join(f'<div class="r{" n" if "這次" in t else ""}"><span>{t}</span><audio controls preload=metadata src="{uri(p, c)}"></audio></div>' for t, p, c in L) + "</section>"
    (O / name).write_text(f'<!doctype html><html lang=zh-Hant><meta charset=utf-8><meta name=viewport content="width=device-width"><title>{title}</title><style>{css}</style><h1>{title}</h1><p>每段 24 秒，<b>第 4–20 秒是補上的</b>。先聽 ①，再聽 ② 或 ③，確認是不是同一段旋律，最後聽 ④⑤。①②③ 前 4 秒和後 4 秒是靜音。</p><p>使用正確的調，拍點讀自原曲，樂團由前後段落延續，只有旋律是模型生成的。音檔來自 MUSDB18，僅供非商業研究，請勿公開上傳。</p>{out}'); print(name, len(ids), round((O / name).stat().st_size / 1e6, 1), "MB")
if __name__ == "__main__": page5(FIVE, "demo_v5.html", "哼唱補全 Demo 第 5 版（5 首）"); page5(ALL, "demo_v5_all20.html", "哼唱補全 Demo 第 5 版（隨機 20 首，未挑選）")
