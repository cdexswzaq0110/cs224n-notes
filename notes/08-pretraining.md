# 08 預訓練：BERT、GPT、T5 與 Scaling Laws

> 對應講次：W25 Lecture 9「Pretraining」；W26 Lecture 7「Pretraining (Scaling, Systems, Data)」
> 核心論文：Peters et al. (2018) ELMo；Radford et al. (2018, 2019) GPT / GPT-2；Devlin et al. (2019) *BERT*；Raffel et al. (2020) *T5*；Brown et al. (2020) *GPT-3: Language Models are Few-Shot Learners*；Kaplan et al. (2020) *Scaling Laws for Neural Language Models*；Hoffmann et al. (2022) *Chinchilla*；Meta (2024) *The Llama 3 Herd of Models*
> 對應作業：W25 A4「Self-supervised learning and fine-tuning with Transformers」

## 學習目標

- 理解「預訓練 + 微調」範式為何有效
- 掌握三種架構的預訓練目標：decoder（LM）、encoder（MLM）、encoder-decoder（span corruption）
- 理解 BERT 的遮罩策略細節與 GPT-3 的 in-context learning
- 理解 scaling laws 與 Chinchilla 最佳化的計算分配
- 了解預訓練資料的處理流程與分散式訓練系統的基本概念

---

## 1. 為什麼要預訓練？

### 1.1 從「預訓練詞向量」到「預訓練整個模型」

**過去（~2017）**：
- 用 word2vec/GloVe 初始化詞嵌入（只有第一層是預訓練的）
- 上層的 LSTM 等從零開始在任務資料上訓練
- 問題：下游任務資料通常很少，大部分「語言理解」要從頭學；而且詞向量**不看上下文**（"bank" 只有一個向量）

**現在（2018–）**：
- **整個模型**都預訓練
- 模型學到：語言表示、參數初始化、機率分布（可直接取樣生成）

### 1.2 「從重建輸入中學習」

自監督預訓練的核心：遮掉/隱藏輸入的一部分，訓練模型重建它。能從中學到什麼？

| 例句（預測空格） | 學到的知識 |
|---|---|
| Stanford University is located in ___, California. | 世界知識（trivia） |
| I put ___ fork down on the table. | 句法 |
| The woman walked across the street, checking for traffic over ___ shoulder. | 指代消解（coreference） |
| I went to the ocean to see the fish, turtles, seals, and ___. | 詞彙語意 / 主題 |
| Overall, the value I got from the two hours watching it was the sum total of the popcorn and the drink. The movie was ___. | 情感 |
| Iroh went into the kitchen to make some tea. Standing next to Iroh, Zuko pondered his destiny. Zuko left the ___. | 推理 |
| I was thinking about the sequence that goes 1, 1, 2, 3, 5, 8, 13, 21, ___ | 數學 |

### 1.3 預訓練 + 微調範式

1. **預訓練（Pretraining）**：在海量無標註文字上做語言建模，得到參數 $\hat\theta$
2. **微調（Finetuning）**：以 $\hat\theta$ 為初始值，在少量標註資料上訓練目標任務

**為何有效？** 從最佳化角度：預訓練提供一個好的起點 $\hat\theta$，微調在其附近搜尋 $\theta$；而 $\hat\theta$ 附近的局部極小值似乎**泛化得特別好**，梯度也比較好傳播。

---

## 2. 三種架構的預訓練

### 2.1 Decoder 預訓練：語言模型

$$
\max_\theta \sum_t \log p_\theta(w_t \mid w_{1:t-1})
$$

**微調用法 1（分類）**：取最後一個詞的隱藏狀態 $h_T$，接一個新的線性層： $y \sim A h_T + b$， $A, b$ 從零學起，梯度回傳到整個網路。

**微調用法 2（生成）**：直接把 decoder 當作生成器，在對話、摘要等任務上繼續做 LM 訓練。

#### GPT（Radford et al. 2018）
- 12 層 Transformer decoder，768 維，FFN 3072 維
- BPE 40,000 merges
- 在 BooksCorpus（7000+ 本書，有長距離上下文）上訓練
- 微調時把輸入格式化成特殊 token 序列，例如自然語言推論（NLI）：

```
[START] The man is in the doorway [DELIM] The person is near the door [EXTRACT]
→ 對 [EXTRACT] 的隱藏狀態做分類：entailment / contradiction / neutral
```

#### GPT-2（2019）
- 1.5B 參數，WebText（40GB，Reddit 上 karma ≥ 3 的外連網頁）
- 展示了**零樣本**（zero-shot）能力：不微調，直接用提示做任務

#### GPT-3（Brown et al. 2020）與 In-Context Learning
- 175B 參數，~300B tokens
- **In-context learning（上下文學習）**：在提示中給幾個範例，模型**不更新參數**就能做新任務

```
Translate English to French:     ← 任務描述
sea otter => loutre de mer       ← 範例（few-shot）
peppermint => menthe poivrée
plush giraffe => girafe peluche
cheese =>                        ← 提示
```

- 模型越大，few-shot 能力提升越明顯（**湧現**（emergence）的早期觀察）

### 2.2 Encoder 預訓練：Masked Language Modeling

Encoder 看得到雙向上下文，不能直接做標準語言建模（會看到答案）。

**做法（BERT, Devlin et al. 2019）**：隨機遮掉部分輸入，預測被遮掉的詞：

$$
h_1, \dots, h_T = \text{Encoder}(w_1, \dots, w_T), \qquad y_i \sim A h_i + b
$$

只對被遮掉的位置計算損失。若 $\tilde{x}$ 是遮罩後的輸入，學習 $p_\theta(x \mid \tilde{x})$。

#### BERT 的遮罩細節（面試常考！）

隨機選 **15%** 的 subword token，其中：
- **80%** 替換成 `[MASK]`
- **10%** 替換成**隨機 token**
- **10%** **保持不變**（但仍要預測）

**為什麼不全部換成 `[MASK]`？** 微調與推論時**不會出現** `[MASK]`。若預訓練總是 `[MASK]`，模型可能只在看到 `[MASK]` 時才建立好的表示，對未遮罩的詞「偷懶」。隨機與不變的設定迫使模型對**每個詞**都建立強健的表示。

#### Next Sentence Prediction（NSP）

BERT 輸入兩段文字 `[CLS] A [SEP] B [SEP]`，額外預測 B 是否真的是 A 的下一段。後續 RoBERTa 發現 **NSP 沒用**，移除後更好。

#### BERT 規格
- BERT-base：12 層、768 維、12 heads，110M 參數
- BERT-large：24 層、1024 維、16 heads，340M 參數
- 資料：BooksCorpus（800M 詞）+ 英文 Wikipedia（2,500M 詞）
- 在 64 TPU 晶片上訓練 4 天（當時算很貴）；微調在單一 GPU 上即可

BERT 在 GLUE、SQuAD 等 benchmark 上大幅超越先前方法，成為 2018–2020 的標配。

#### BERT 的延伸
- **RoBERTa**（Liu et al. 2019）：更多資料、訓練更久、移除 NSP、動態遮罩 → 明顯更好。**教訓：BERT 訓練不足**
- **SpanBERT**：遮掉連續的 span 而非單一 token，任務更難、學得更好
- **ELECTRA**：判別「哪個 token 被替換過」，所有位置都提供學習訊號，更有效率
- **DeBERTa**：解耦內容與位置的注意力

#### Encoder 的限制
- **無法自然地生成文字**（沒有自迴歸結構）——所以生成任務改用 decoder 或 encoder-decoder

### 2.3 Encoder-Decoder 預訓練：Span Corruption（T5）

**T5（Text-to-Text Transfer Transformer，Raffel et al. 2020）**：

把輸入中不同長度的 span 換成唯一的佔位符（sentinel），decoder 要輸出被遮掉的 span：

```
原文：   Thank you for inviting me to your party last week.
輸入：   Thank you <X> me to your party <Y> week.
目標：   <X> for inviting <Y> last <Z>
```

- 對 decoder 端而言，這仍像是語言建模
- **所有任務都轉成 text-to-text**：翻譯、分類（輸出 "positive"）、迴歸（輸出 "3.8"）
- T5 論文做了大量實驗比較架構與目標，發現 encoder-decoder + span corruption 效果最好
- 意外發現：T5 微調後能做**閉卷問答（closed-book QA）**——直接從參數中取出知識，且模型越大越好

### 2.4 ELMo：上下文詞向量的先驅（Peters et al. 2018）

- 預訓練一個雙向 LSTM 語言模型（前向 LM + 後向 LM 分開訓練）
- 下游任務使用**各層隱藏狀態的加權組合**作為上下文詞向量
- 「bank」在不同句子中有不同向量 → 解決一詞多義
- 在 6 個任務上大幅提升，開啟了上下文表示的時代

---

## 3. 預訓練實務：Scaling、Data、Systems（W26 L7）

### 3.1 Scaling Laws

**Kaplan et al. (2020)**：語言模型的測試損失與**參數量 $N$**、**資料量 $D$**、**計算量 $C$** 呈**冪律**（power law）關係：

$$
L(N) \approx \left(\frac{N_c}{N}\right)^{\alpha_N}, \quad L(D) \approx \left(\frac{D_c}{D}\right)^{\alpha_D}, \quad L(C) \approx \left(\frac{C_c}{C}\right)^{\alpha_C}
$$

在 log-log 圖上是直線。意義：**可以用小模型的實驗預測大模型的表現**，指導資源分配。

**Chinchilla（Hoffmann et al. 2022）**：給定計算預算 $C \approx 6ND$，最佳分配是

$$
N_{\text{opt}} \propto C^{0.5}, \qquad D_{\text{opt}} \propto C^{0.5}
$$

**經驗法則：每個參數約需 20 個訓練 token。** 例：Chinchilla（70B 參數、1.4T tokens）勝過 Gopher（280B 參數、300B tokens），計算量相同。結論：GPT-3 等早期大模型**訓練不足（undertrained）**。

**Chinchilla 之後**：由於**推論成本**與參數量成正比，實務上會「過度訓練」較小的模型。例如 LLaMA 3 8B 用了 15T tokens（約 1875 tokens/參數），遠超 Chinchilla 最佳值，但推論便宜得多。

### 3.2 預訓練資料

典型資料來源與流程（以 Llama 3 技術報告為例）：

1. **來源**：網頁（Common Crawl）、程式碼（GitHub）、書籍、論文（arXiv）、Wikipedia、多語言資料
2. **清理**：
   - 去除 HTML 樣板、抽取正文
   - **去重（deduplication）**：URL 去重、文件級 MinHash 近似去重、行級去重
   - **啟發式過濾**：n-gram 重複率、髒話比例、長度
   - **模型式過濾**：用分類器（如 fastText、以 LLM 標註訓練的品質分類器）篩選高品質文本
   - **去除個資（PII）與不安全內容**
3. **資料混合比例（data mix）**：Llama 3 約為 50% 一般知識、25% 數學與推理、17% 程式碼、8% 多語言
4. **退火（annealing）**：訓練最後階段在高品質資料上降低學習率，提升表現

> **資料品質與規模同樣重要。** 近年許多進展（Phi 系列、FineWeb-Edu）來自更好的資料過濾，而非更大的模型。

### 3.3 訓練系統

大模型無法放進單一 GPU，需要分散式訓練：

| 平行化方式 | 切分什麼 | 說明 |
|---|---|---|
| **Data Parallelism (DP)** | 資料 | 每個 GPU 有完整模型副本，處理不同 batch，梯度做 all-reduce |
| **ZeRO / FSDP** | 優化器狀態、梯度、參數 | 把 DP 中重複的狀態切分到各 GPU，需要時再收集 |
| **Tensor Parallelism (TP)** | 單層的權重矩陣 | 例如把 $W$ 按行/列切到不同 GPU（Megatron-LM） |
| **Pipeline Parallelism (PP)** | 不同層 | GPU 1 放第 1–8 層、GPU 2 放第 9–16 層……用 micro-batch 減少閒置 |
| **Sequence / Context Parallelism** | 序列長度 | 長上下文訓練 |

Llama 3 405B 使用 4D 平行（TP + PP + CP + FSDP），在 16K 張 H100 上訓練。

**記憶體估算**：用 Adam + 混合精度時，每個參數約需 16 bytes（bf16 參數 2 + bf16 梯度 2 + fp32 主權重 4 + Adam 的 $m, v$ 各 4），還不含激活值。7B 模型光這部分就要 ~112GB。

**混合精度訓練**：前向/反向用 bf16（或 fp16），主權重與優化器狀態保留 fp32。bf16 的指數位與 fp32 相同，不需要 loss scaling。

**MFU（Model FLOPs Utilization）**：實際達到的 FLOPs / 硬體峰值 FLOPs，好的大規模訓練約 40–50%。

---

## 4. 微調方式總覽

| 方式 | 更新哪些參數 | 適用 |
|---|---|---|
| 全參數微調（full finetuning） | 全部 | 資料多、算力足 |
| 只訓練分類頭（linear probing） | 最後一層 | 評估表示品質 |
| **參數高效微調（PEFT）** | 少量新增參數 | 第 10 章 |
| 提示 / In-context learning | 不更新 | 第 10 章 |

---

## 5. 作業導讀：W25 A4（minGPT 預訓練與微調）

W25 的 A4 以 Karpathy 的 minGPT 為基礎（具體內容可能每年調整），典型任務：
1. 實作或補完 Transformer 中的注意力（含 causal mask）
2. 用「出生地」資料集（名人 → 出生地）做**微調**，觀察沒預訓練時準確率極低
3. 在 Wikipedia 文本上用 **span corruption 類目標**預訓練，再微調 → 準確率顯著提升
4. 實作一種**注意力變體**（例如 RoPE 相對位置）並比較
5. 思考題：預訓練模型為何能「記住」知識？模型產生錯誤事實（幻覺）的風險？

關鍵觀察：**沒有預訓練時，模型無法憑空知道某人的出生地；預訓練讓模型把世界知識存進參數裡。**

---

## 重點整理

- 預訓練整個模型 > 只預訓練詞向量；自監督目標 = 重建被隱藏的輸入
- **Decoder**：下一詞預測（GPT 系列）；GPT-3 展示 in-context learning
- **Encoder**：MLM（BERT），15% token；80% `[MASK]` / 10% 隨機 / 10% 不變；RoBERTa 證明 BERT 訓練不足
- **Encoder-decoder**：span corruption（T5），一切皆 text-to-text
- **Scaling laws**：損失與 $N, D, C$ 呈冪律；Chinchilla：每參數約 20 tokens；實務上因推論成本而過度訓練小模型
- 資料：去重、過濾、混合比例比想像中更關鍵
- 系統：DP / FSDP / TP / PP；混合精度 bf16；Adam 每參數約 16 bytes

## 自我檢測

1. 為什麼 BERT 不能直接用標準的從左到右語言模型目標訓練？
2. BERT 的 80/10/10 遮罩策略各自的目的是什麼？
3. 計算預算固定為 $C = 6 \times 10^{23}$ FLOPs，依 Chinchilla 法則（ $D \approx 20N$），最佳參數量與資料量約為多少？
4. 為什麼現代 LLM 會刻意「違反」Chinchilla 最佳比例？
5. 為什麼 encoder-only 模型不適合生成文字？
6. 訓練一個 13B 參數的模型（Adam、混合精度），光是參數 + 梯度 + 優化器狀態需要多少記憶體？

<details>
<summary>參考答案</summary>

1. Encoder 是雙向的，每個位置都看得到整個序列（包含要預測的詞），會直接「抄答案」。
2. `[MASK]`：主要的預測訊號；隨機 token：讓模型不能信任任何輸入詞、必須用上下文驗證；不變：讓模型對真實詞也建立好的表示，減少預訓練與微調的不一致。
3. $6ND = 6N(20N) = 120N^2 = 6\times 10^{23}$ → $N^2 = 5\times 10^{21}$ → $N \approx 7\times 10^{10}$（70B）， $D \approx 1.4\times10^{12}$（1.4T tokens）。正好是 Chinchilla 的設定。
4. Chinchilla 最佳化的是「訓練計算量下的損失」，但模型部署後推論成本與參數量成正比且會被呼叫非常多次；用更多資料訓練較小模型，總成本（訓練 + 推論）更低。
5. 沒有自迴歸的因果結構，無法自然定義 $p(w_t \mid w_{\lt t})$；要生成必須反覆遮罩與填空，效率差且品質不佳。
6. $13 \times 10^9 \times 16$ bytes $\approx 208$ GB，需要多張 GPU 搭配 FSDP/ZeRO 切分。

</details>

## 延伸閱讀

- Devlin et al. (2019). *BERT*
- Smith (2019). *Contextual Word Representations: A Contextual Introduction*
- Jay Alammar. *The Illustrated BERT, ELMo, and co.*
- Raffel et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*（T5）
- Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models*
- Meta AI (2024). *The Llama 3 Herd of Models*
- Stanford CS336: *Language Modeling from Scratch*（想深入預訓練系統的話）
