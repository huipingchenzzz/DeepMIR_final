# 相關論文整理（2026-12-12）

題目：用哼唱替換歌曲中段，依前後文修正調性與節奏

閱讀程度：★ 讀過摘要並查過內文相關段落；☆ 只讀摘要；△ 先前查到，這次沒有重讀

## 1. 哼唱／歌聲修正（和「修正」部分最接近）

| 論文 | 做什麼 | 和我們的差別 |
|---|---|---|
| ★ [MIDIBack](https://arxiv.org/abs/2609.28008)（2026/9） | 把歌聲和伴奏都轉成 MIDI，用 BERT 依伴奏和聲修正音高。有伴奏時準確率 81.5%，拿掉剩 35.8% | 整體偏移只有 0.25–1 個半音；修正時看得到整段伴奏；不改節奏；不生成音樂 |
| ★ [Deep Autotuner](https://arxiv.org/abs/2002.05511)（2020） | 依伴奏預測每個音要修多少 | 偏移上限 1 個半音；需要同步的伴奏 |
| ★ [Reference-Free Pitch Correction](https://arxiv.org/abs/2610.11524)（2026/10） | 不需伴奏，用估計的調排序候選音高。真實業餘與專業配對錄音 73.25% → 83.43% | 調是從歌聲本身估的，不是對到另一首歌；應用情境有提到哼唱 |
| ☆ [BERT-APC](https://arxiv.org/abs/2511.20006)（2025/11） | 用音樂語言模型推測原本想唱的音 | 不看伴奏 |

## 2. 片段替換／補全

| 論文 | 做什麼 | 和我們的差別 |
|---|---|---|
| ★ [P-MUSE](https://arxiv.org/abs/2608.01920)（2026/8） | 給 MIDI，重新生成一段並接回前後文 | 鋼琴、吉他、貝斯、鼓等樂器音軌，不是完整混音；MIDI 必須正確；要訓練 |
| ☆ [AIR](https://arxiv.org/abs/2402.09508)（2024） | 在 MusicGen 上補全，可用鼓、和弦、鋼琴控制 | 沒有哼唱 |
| △ [MuseControlLite](https://arxiv.org/abs/2506.18729)（2025） | 我們的基底：補全加旋律控制 | 旋律取自真實音檔，假設是準的 |
| ★ [SimDPS](https://arxiv.org/abs/2611.11522)（ISMIR 2026） | 從同一首歌找相似段落來引導長片段補全，免訓練 | 使用者不能控制旋律 |
| ★ [MusicFlux](https://arxiv.org/abs/2611.13834)（2026/11） | 文字引導的生成、補全、修復 | 只有文字控制 |
| ★ [Stable Audio 3](https://arxiv.org/abs/2605.17991)（2026/5） | 內建補全；small 與 medium 開放權重 | 沒有旋律控制；可當未來的基底 |

## 3. 免訓練的旋律控制

| 論文 | 做什麼 | 和我們的差別 |
|---|---|---|
| ★ [Melody Guidance Without Retraining](https://arxiv.org/abs/2610.32211)（2026/10） | 推論時用可微分音高偵測器引導旋律 | 目標旋律要準；未來工作就是「依目標旋律做長片段補全」，網站已有初步結果 |
| ☆ [Pitch-class Steering](https://arxiv.org/abs/2609.04516)（2026/9） | 在 Stable Audio Open 上用小型探測器引導音名 | 和我們同一個基底；只測 27 次；隊友的和弦引導可參考 |

## 4. 哼唱或歌聲生成伴奏

| 論文 | 做什麼 | 和我們的差別 |
|---|---|---|
| ☆ [LaDA-Band](https://arxiv.org/abs/2604.11052)（2026/4） | 人聲生成整首伴奏 | 伴奏配合人聲；我們相反，是人聲配合既有伴奏 |
| △ [AnyAccomp](https://arxiv.org/abs/2509.14052)（2025） | 量化旋律特徵，對不同人聲來源更穩定 | 處理音源差異，不是走音 |
| △ [SingSong](https://arxiv.org/abs/2301.12662)（2023） | 歌聲生成伴奏；對照組用拍點和調檢索伴奏 | 同上 |
| △ [MusicLM](https://arxiv.org/abs/2301.11325)（2023）、[Humming2Music](https://www.ijcai.org/proceedings/2023/840)（2023） | 哼唱當旋律條件，生成新音樂 | 從零生成，不是替換 |
| ★ [Query-by-Melody](https://arxiv.org/abs/2610.25371)（2026/10） | 用哼唱、口哨找歌 | 模擬口哨訓練的進步沒有轉移到真實口哨，提醒我們必須用真人錄音測 |

## 5. 選調：旋律和伴奏合不合

| 論文 | 用途 |
|---|---|
| ★ [Stem-JEPA](https://arxiv.org/abs/2408.02514)（ISMIR 2024，有程式碼） | 自監督判斷音軌和伴奏合不合，在 MUSDB18 上測。可試著對 12 種移調各打一個分數 |
| ☆ [Stem Compatibility](https://arxiv.org/abs/2103.14208)（AAAI 2021） | 用調或速度錯開的組合當負例訓練，可參考做「配對模型」 |

## 6. 鼓與音色

| 論文 | 用途 |
|---|---|
| ★ [DARC](https://arxiv.org/abs/2601.02357)（2026/1） | 依其他音軌加上節奏提示生成鼓；作者自述音質不佳 |
| ☆ [TRIA](https://arxiv.org/abs/2509.15625)（2025） | 給節奏和鼓的音色範例來生成鼓，可能取代目前「複製原曲的鼓」 |
| ★ [MuseTimbre](https://arxiv.org/abs/2609.30548)（2026/9，有程式碼） | 在凍結的 Stable Audio 3 上用參考音檔指定音色，對應「都變成電吉他」的問題 |
| △ [Music ControlNet](https://arxiv.org/abs/2311.07069)（2023） | 已提到單一旋律會讓伴奏變單薄 |

## 7. 資料與評估

| 論文 | 用途 |
|---|---|
| ★ [HumTrans](https://arxiv.org/abs/2309.09623)（2023） | 10 位大學生，主修音樂或精通至少一種樂器，**不能稱為業餘** |
| ★ [Dynamic HumTrans](https://arxiv.org/abs/2410.05455)（2024） | 指出 HumTrans 的起訖時間標註不準，並釋出修正版 |
| ☆ [MuseCPEval](https://arxiv.org/abs/2512.14629)（ISMIR 2026，有程式碼） | 評估編輯後該保留的音樂特徵有沒有保留 |

## 搜尋範圍

網路搜尋，加上 arXiv 2025/1–2026/12 摘要關鍵字（humming、inpainting、melody、pitch correction、accompaniment、drum 等）。不含尚未公開的投稿，也沒有逐一查引用關係，所以不能寫成「首次」。
