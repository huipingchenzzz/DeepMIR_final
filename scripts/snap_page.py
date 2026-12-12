"""Local listening page for the snapping stage. MUSDB / HumTrans audio: keep on this machine, do not publish."""
import json, subprocess, html
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R = Path("/home/md-531-3080/Desktop/DeepMIR_final"); O = R / "outputs/snap_demo"; L = json.loads((O / "light.json").read_text())
D = {r["id"]: r for r in json.loads((R / "outputs/snap_musdb_dev.json").read_text())["rows"]}; G = json.loads((O / "gen_scores.json").read_text()) if (O / "gen_scores.json").exists() else {}
W = [f for f in O.glob("*.wav")]
def enc(f): subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f, "-b:a", "160k", f.with_suffix(".mp3")], check=True); f.unlink()
list(ThreadPoolExecutor(6).map(enc, W))
def a(f, t, s="", c=""): return f'<div class="c {c}"><b>{t}</b><audio controls preload="none" src="{html.escape(f)}"></audio><span>{s}</span></div>'
sc = L["scale"]["v"]; S = lambda k: f'{sc[k]["tol"]:.2f}'
cal = [("exact", "完全照原旋律", ""), ("late150", "整段晚 0.15 秒", ""), ("late300", "整段晚 0.3 秒", "盲點：分數偏高"), ("wrong30", "約三成音符唱錯", ""), ("wrong60", "約六成音符唱錯", ""), ("semitone", "整段高半音", "和伴奏衝突，0 分合理"), ("fifth", "整段低五個半音", "盲點：可能還算和諧，卻是 0 分")]
A = "".join(a(f"scale_{k}.mp3", t, f"分數 <em>{S(k)}</em>" + (f"<br>{n}" if n else ""), "warn" if "盲點" in n else "") for k, t, n in cal)
B = "".join(f'<h3>{i + 1}. {h["id"]}</h3><div class="g">' + a(f"hum{i}_0.mp3", "真人哼唱") + a(f"hum{i}_1.mp3", "修正前", f'音符正確率 <em>{h["before"]:.2f}</em>｜{h["n"][0]} 個音') + a(f"hum{i}_2.mp3", "＋調性吸附", f'音符正確率 <em>{h["after"]:.2f}</em>｜{h["n"][1]} 個音', "our") + a(f"hum{i}_3.mp3", "＋拍點吸附", "音同左，時間對到拍點", "our") + a(f"hum{i}_4.mp3", "正確樂譜", f'{h["n"][2]} 個音') + "</div>" for i, h in enumerate(L["hum"]))
C = ""
for j, (i, g) in enumerate(G.items()):
    r = D[i]; s = r["s"]; f = r["info"]; K = {"before": "key_true", "after": "beat_truekey", "true": "original"}; N = {"before": "修正前", "after": "修正後", "true": "原旋律（上限）"}
    C += f'<h3>{j + 1}. {html.escape(r["song"])}</h3><p class="m">哼唱速度差 {abs(1 - f["true_ratio"]) * 100:.1f}%，' + ("程式判斷不需校正" if f["ratio"] == 1 else f'校正後剩 {abs(f["ratio"] / f["true_ratio"] - 1) * 100:.1f}%') + '</p><div class="g">' + a(f"{i}__1_backing.mp3", "伴奏（未挖空）") + a(f"{i}__2_hum.mp3", "模擬哼唱", "原唱移調＋變速") + "</div>"
    C += '<div class="g">' + "".join(a(f"{i}__guide_{k}.mp3", f"送進模型的旋律：{N[k]}", f'旋律分數 <em>{s[K[k]]["tol"]:.2f}</em>', "our" if k == "after" else "") for k in K) + '</div><div class="g">' + "".join(a(f"{i}__gen_{k}.mp3", f"模型生成：{N[k]}", f'旋律分數 <em>{g[k]["mel_tol"]:.2f}</em>', "our" if k == "after" else "") for k in K) + "</div>"
cells = lambda y, t, hit=(): "".join(f'<rect x="{110 + 46 * i}" y="{y}" width="44" height="30" rx="3" class="{"h" if i in hit else "n"}"/><text x="{132 + 46 * i}" y="{y + 20}" text-anchor="middle">{p}</text>' for i, p in enumerate(t))
ref, outp = "C C C D D E E E G G".split(), "C C D D D E E F G G".split(); svg = f'<svg viewBox="0 0 600 120" role="img" aria-label="逐格比對示意：十格中八格音名相同，得分零點八"><text x="0" y="30">正確旋律</text>{cells(10, ref)}<text x="0" y="75">待評旋律</text>{cells(55, outp, [i for i in range(10) if ref[i] == outp[i]])}<text x="110" y="110" class="s">10 格裡 8 格相同 → 0.80（實際每格 0.01 秒）</text></svg>'
T = json.loads((R / "outputs/snap_musdb_test.json").read_text())["rows"]; mean = lambda k: sum(r["s"][k]["tol"] for r in T) / len(T); ok = [(r["info"]["new"] - r["info"]["true"]) % 12 == 0 for r in T]; ks = lambda v: [r["s"]["beat"]["tol"] for r, o in zip(T, ok) if o == v]; av = lambda x: sum(x) / len(x)
H = json.loads((R / "outputs/snap_humtrans_final.json").read_text())["mean"]
tab = lambda rows: "<table>" + "".join("<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{c}</{'th' if i == 0 else 'td'}>" for c in r) + "</tr>" for i, r in enumerate(rows)) + "</table>"
t1 = tab([("業餘哼唱（HumTrans，87 段）", "修正前", "修正後"), ("音符正確率", f'{H["p/simple"]:.2f}', f'<b>{H["p/viterbi+key"]:.2f}</b>'), ("起音落在正確拍點附近（±0.12 拍）", f'{H["t/as sung"]:.2f}', f'<b>{H["t/+beat snap"]:.2f}</b>')])
t2 = tab([("真實歌曲＋專業歌聲（MUSDB，45 首）", "旋律分數"), ("給正確的調，修正前", f'{mean("key_true"):.2f}'), ("給正確的調，修正後", f'{mean("beat_truekey"):.2f}（差異不顯著）'), ("全自動，選對調的歌", f"<b>{av(ks(True)):.2f}</b>（{sum(ok)} 首）"), ("全自動，選錯調的歌", f"<b>{av(ks(False)):.2f}</b>（{len(ok) - sum(ok)} 首）"), ("隨便拿別首歌的旋律（碰巧相符）", f'{mean("chance"):.2f}')])
g8 = lambda k: sum(D[i]["s"][k]["tol"] for i in G) / max(1, len(G))
(O / "index.html").write_text(f'''<!DOCTYPE html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>調性與拍點吸附試聽</title><style>
body{{font:16px/1.65 "Noto Sans TC","Microsoft JhengHei",system-ui,sans-serif;color:#1b2a2b;background:#fff;max-width:1180px;margin:0 auto;padding:32px 20px 80px}}h1{{font-size:32px;line-height:1.25;color:#0e3b3e;margin:0 0 8px}}h2{{font-size:24px;color:#0e3b3e;margin:52px 0 8px}}h3{{font-size:17px;margin:28px 0 6px;overflow-wrap:anywhere}}p{{max-width:72ch;margin:6px 0}}.m{{color:#566466;font-size:14px}}
.g{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:8px 0}}.c{{background:#eef1f1;border-radius:8px;padding:10px 12px;min-width:0}}.our{{background:#fce9e3}}.c b{{display:block;font-size:14px}}.c span{{font-size:14px;color:#445}}.c em{{font-style:normal;font-weight:700;color:#1b2a2b}}audio{{width:100%;height:36px;margin:6px 0 2px}}.warn span{{color:#a5321a}}
table{{border-collapse:collapse;margin:14px 0;font-size:15px}}th,td{{text-align:left;padding:8px 22px 8px 0;border-bottom:1px solid #c5cecf}}svg{{width:100%;max-width:620px;margin:10px 0}}svg text{{font-size:14px;fill:#1b2a2b}}svg .s{{fill:#566466}}svg .n{{fill:#eef1f1;stroke:#8a9799}}svg .h{{fill:#bfe0dc;stroke:#2b7a78}}li{{max-width:72ch}}</style>
<h1>調性與拍點吸附試聽</h1><p>橘底是這次新做的修正。樣本都是隨機抽的，沒有挑好聽的。音檔含 MUSDB18 與 HumTrans 內容，只供自己研究使用，請勿上傳公開。</p>
<h2>1. 分數怎麼算</h2><p><b>旋律分數</b>：把 16 秒切成每 0.01 秒一格，有旋律的格子逐一比對「音名」是否相同（不分八度），相同的比例就是分數。前後差 0.1 秒以內也算對。</p>{svg}<p><b>音符正確率</b>（只用在業餘哼唱）：比對音符順序，漏掉、多出、唱錯各算一個錯，不看時間，因為這份資料的樂譜時間本身不夠準。</p><p>下面用同一段旋律故意弄壞，讓你對照分數和聽感（{html.escape(L["scale"]["song"])}，第 2 秒起是旋律）：</p><div class="g">{A}</div>
<p><b>分數看不出來的事：</b>好不好聽、接縫順不順、伴奏自不自然、音色像不像。長音多的旋律，晚了 0.3 秒分數仍然很高；換一個合理的調也會是 0 分。所以分數只能用來比較「有沒有照著指定的旋律走」，好不好聽要靠你聽。</p>
<h2>2. 業餘哼唱：只聽旋律</h2><p>這裡差別最明顯。旋律用簡單的合成音播放，還沒經過音樂生成模型。調性由整首歌的樂譜提供，拍子是模擬的固定速度。</p>{B}
<h2>3. 真實歌曲：伴奏＋旋律，以及模型生成</h2><p>「哼唱」是把原唱移調、變速做成的。三個版本都給<b>正確的調</b>，所以只比較吸附的效果。第 4–20 秒是被替換的部分。「送進模型的旋律」那排用合成音疊在原伴奏上，適合判斷旋律對不對；「模型生成」那排才是成品。</p><p><b>注意：</b>這 8 首剛好進步較多（送進模型的旋律平均 {g8("key_true"):.2f} → {g8("beat_truekey"):.2f}）。放到全部 45 首考試歌曲，平均只有 {mean("key_true"):.2f} → {mean("beat_truekey"):.2f}，所以不要只憑這 8 首判斷。</p>{C or "<p>（生成中）</p>"}
<h2>4. 整體數字（沒參與調參的資料）</h2>{t1}{t2}</html>''')
print("page ok", len(G), "songs", sum(1 for _ in O.glob("*.mp3")), "mp3")
