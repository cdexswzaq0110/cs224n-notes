# 11 基準測試與評估（Benchmarking and Evaluation）

> 對應講次：W25 Lecture 12、W26 Lecture 11「Benchmarking and Evaluation」；W25 客座 Shunyu Yao「The Second Half: Model Evaluation and Benchmarking」
> 核心論文：Bowman & Dahl (2021) *What Will it Take to Fix Benchmarking in NLU?*；Hendrycks et al. (2021) *MMLU*；Liang et al. (2022) *HELM*；Zheng et al. (2023) *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*；Dubois et al. (2024) *Length-Controlled AlpacaEval*；Jimenez et al. (2024) *SWE-bench*
> 對應作業：W26 A4「Large language model benchmarking and evaluation」

## 學習目標

- 理解評估在 NLP 研究與開發中的角色
- 區分封閉式（close-ended）與開放式（open-ended）評估
- 掌握常用指標：Accuracy、F1、EM、BLEU、ROUGE、BERTScore、pass@k、perplexity
- 理解 LLM-as-a-judge、Chatbot Arena（Elo / Bradley–Terry）的原理與偏差
- 認識資料污染、benchmark 飽和等問題，以及 agent 評估的新趨勢

---

## 1. 為什麼評估很重要？

評估的用途：
1. **開發時**：選模型、調超參數、早停（用 dev set）
2. **研究時**：判斷方法是否真的有進步（用 test set）
3. **部署前**：確認模型在真實場景中可用、安全
4. **指引領域方向**：benchmark 定義了「什麼是進步」——好的 benchmark 推動領域發展（ImageNet、SQuAD、GLUE），壞的 benchmark 讓大家優化錯誤的東西

> 「你無法改進你無法衡量的東西。」但也要記得 **Goodhart's law**：當指標變成目標，它就不再是好指標。

---

## 2. 封閉式評估（Close-ended）

答案有限且明確，可以自動評分。

### 2.1 常見任務與指標

| 任務 | 例子 | 指標 |
|---|---|---|
| 分類 | 情感分析（SST-2）、NLI（MNLI） | Accuracy、F1 |
| 序列標註 | NER（CoNLL-2003） | Entity-level F1 |
| 抽取式 QA | SQuAD | Exact Match（EM）、token F1 |
| 多選題 | MMLU、HellaSwag、ARC | Accuracy |
| 數學 | GSM8K、MATH、AIME | 最終答案正確率 |
| 程式 | HumanEval、MBPP、LiveCodeBench | pass@k |

### 2.2 Precision、Recall、F1

$$
\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2PR}{P + R}
$$

- **Macro-F1**：每個類別算 F1 再平均（各類別權重相同，重視少數類別）
- **Micro-F1**：先加總所有 TP/FP/FN 再算（等同多類別時的 accuracy）
- 類別不平衡時，accuracy 會誤導（99% 是負類時全猜負類就有 99%）

### 2.3 pass@k（程式生成）

對每題取樣 $n$ 個解（ $n \ge k$），其中 $c$ 個通過測試。**不偏估計量**：

$$
\text{pass@}k = \mathbb{E}_{\text{problems}}\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right]
$$

即「隨機選 $k$ 個解，至少一個正確」的機率。

```python
import numpy as np
def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))   # 數值穩定版
```

### 2.4 多任務 Benchmark 的演進

| Benchmark | 年份 | 內容 | 狀態 |
|---|---|---|---|
| GLUE | 2018 | 9 個句子理解任務 | 2019 年即被 BERT 類模型超越人類基準 |
| SuperGLUE | 2019 | 更難的 8 個任務 | 很快也飽和 |
| **MMLU** | 2021 | 57 個學科的多選題（大學、專業程度） | LLM 時代的標準指標，頂級模型已 > 90% |
| BIG-bench | 2022 | 200+ 任務，社群貢獻 | |
| **HELM** | 2022 | 整體評估框架：多情境 × 多指標 | |
| MMLU-Pro、GPQA | 2024 | 更難、10 選項、研究生程度問題（Google-proof） | |
| Humanity's Last Exam | 2025 | 專家出題的極難問題 | |

**Benchmark 飽和的週期越來越短**：從推出到被超越，從數年縮短到數月。

### 2.5 MMLU 的評估細節（作業常見）

給模型一個多選題，比較方式有兩種：
1. **比較選項 token 的機率**：看下一個 token 是 "A"/"B"/"C"/"D" 的 logit 哪個大
2. **生成答案再解析**：讓模型自由生成，再從輸出中抽出選項

兩種方式可能得到不同結果！**評估細節（提示格式、few-shot 範例數、答案解析方式）會顯著影響分數**——比較不同論文的數字時要特別小心。

### 2.6 HELM（Holistic Evaluation of Language Models）

Liang et al. (2022)：不只看準確率，還要看多種面向：
- **情境（scenarios）**：QA、摘要、資訊檢索、情感、毒性偵測……
- **指標（metrics）**：準確率、**校準（calibration）**、**強健性（robustness）**、**公平性（fairness）**、**偏見（bias）**、**毒性（toxicity）**、**效率（efficiency）**
- 標準化評估流程，讓不同模型在相同條件下比較

---

## 3. 開放式評估（Open-ended）

生成任務（摘要、翻譯、對話、寫作）有無數個好答案，怎麼評？

### 3.1 基於 n-gram 重疊的指標

- **BLEU**（翻譯，第 06 章）：n-gram **精確率** + 簡短懲罰
- **ROUGE**（摘要）：n-gram **召回率**
  - ROUGE-N：n-gram 重疊
  - ROUGE-L：最長共同子序列（LCS）

**問題**：只看表面詞彙重疊，無法辨識同義詞與改寫。

```
參考：Heck no!
候選 A：Heck yes!    ← 字面重疊高，但意思相反
候選 B：No way!      ← 字面重疊低，但意思相同
```

### 3.2 基於語意的指標

- **BERTScore**（Zhang et al. 2020）：用 BERT 的上下文向量計算候選與參考 token 間的**餘弦相似度**，做貪婪匹配
- **BLEURT**：在人類評分資料上微調的 BERT 評分器

### 3.3 參考答案本身的問題

- 參考答案品質參差不齊（例如 CNN/DM 摘要資料集中的參考摘要是新聞的 bullet points）
- 開放式任務（「寫一首詩」）根本沒有參考答案

### 3.4 人類評估

**黃金標準**，但：
- 慢、貴
- 標註者間一致性（inter-annotator agreement）可能很低
- 結果難以重現
- 評估的面向要定義清楚：流暢度、連貫性、事實正確性、有用性、無害性……
- 標註者可能偏好**看起來**好的答案（長、自信、格式漂亮）而非**真的**正確的答案

### 3.5 LLM-as-a-Judge ⭐

用強大的 LLM（如 GPT-4、Claude）評估其他模型的輸出：

```
[系統] 你是一位公正的評審。請比較以下兩個 AI 助手對使用者問題的回答，
判斷哪一個更好。考慮有幫助性、正確性、深度、創意與細節。
先解釋理由，最後輸出 [[A]]、[[B]] 或 [[C]]（平手）。
[使用者問題] ...
[助手 A 的回答] ...
[助手 B 的回答] ...
```

**MT-Bench**（Zheng et al. 2023）：80 題多輪對話問題，以 GPT-4 評分；GPT-4 評審與人類專家的一致率超過 80%，與人類之間的一致率相當。

**已知偏差**：
| 偏差 | 說明 | 緩解 |
|---|---|---|
| **位置偏差** | 偏好第一個（或第二個）答案 | 交換順序評兩次 |
| **冗長偏差** | 偏好較長的答案 | 長度控制（length-controlled） |
| **自我偏好** | 偏好自己（同家族模型）的輸出 | 用多個不同的評審模型 |
| 數學/推理能力限制 | 無法正確判斷困難問題 | 提供參考答案、CoT 評分 |

**AlpacaEval**：805 個指令，以 LLM 評審計算模型對基準模型（如 GPT-4 Turbo）的**勝率（win rate）**。
**Length-Controlled AlpacaEval 2.0**：用迴歸控制長度差異的影響，與 Chatbot Arena 的相關性從 0.94 提升到 0.98。

### 3.6 Chatbot Arena（LMSYS / LMArena）

- 使用者輸入任意問題，兩個**匿名**模型同時回答，使用者投票選較好的
- 收集數百萬筆投票，以 **Bradley–Terry 模型**（類似西洋棋的 **Elo**）估計每個模型的強度：

$$
P(\text{模型 } i \text{ 勝過模型 } j) = \frac{1}{1 + 10^{(R_j - R_i)/400}}
$$

- 優點：真實使用者、真實問題、難以作弊（匿名、動態）
- 缺點：使用者分布偏向特定族群與問題類型；偏好**風格**（格式、長度、語氣）；可能被針對性最佳化（例如私下測試多個版本只公開最佳的）
- 後續加入「風格控制（style control）」把長度與 markdown 格式的影響分離出來

---

## 4. 評估的常見陷阱

### 4.1 資料污染（Data Contamination）

**測試資料出現在預訓練語料中** → 模型可能只是「背答案」。
- 網路爬蟲語料極大，難以完全排除
- 偵測方式：n-gram 重疊、檢查模型能否逐字補完測試題、比較模型在「題目改寫版」上的表現落差
- 緩解：使用預訓練截止日期之後的新題目（**LiveCodeBench**、**LiveBench**）、私有測試集、動態生成題目

### 4.2 統計顯著性

測試集有限時，兩個模型差 0.5% 可能只是雜訊。
- 用 **bootstrap** 估計信賴區間：從測試集有放回地重抽樣 1000 次，每次計算指標
- 多次隨機種子取平均與標準差

### 4.3 Benchmark 本身的品質

- 標註錯誤：許多 benchmark 有 1–10% 的錯誤標籤（例如 MMLU 中有些題目答案有誤）
- **捷徑（shortcuts / annotation artifacts）**：例如 SNLI 中只看假設句（不看前提）就能達到 67% 準確率，因為「not」、「never」強烈暗示 contradiction
- **對抗式評估**：Jia & Liang (2017) 在 SQuAD 段落中加入干擾句，模型準確率大幅下降

### 4.4 Bowman & Dahl (2021) 對好 Benchmark 的四個要求

1. **有效性（validity）**：好的表現真的代表具備該能力
2. **可靠的標註**：標籤正確且一致
3. **足夠的統計鑑別力**：能區分模型間的真實差異
4. **能揭露有害偏見**

---

## 5. 「下半場」：評估真實世界的效用（Shunyu Yao 客座）

核心論點：AI 發展的「上半場」專注於**開發新方法**去打敗 benchmark；如今通用方法（大規模預訓練 + RL + 推理）已經能解決大多數 benchmark，**「下半場」的關鍵是定義真正有用的問題與評估**。

### 5.1 Agent Benchmark

| Benchmark | 評估什麼 |
|---|---|
| **WebShop** | 在模擬購物網站中根據指令找到並購買正確商品 |
| **SWE-bench** | 解決真實 GitHub repo 中的 issue（以單元測試驗證）；SWE-bench Verified 為人工審核過的子集 |
| **τ-bench（tau-bench）** | 模擬客服情境：agent 需要與使用者（由 LLM 模擬）及工具（API、資料庫）互動並遵守政策；用 pass^k 評估**一致性**（k 次都成功的機率） |
| OSWorld、WebArena | 操作真實電腦與網頁 |
| GAIA | 需要多步推理與工具使用的一般助理問題 |

### 5.2 從 benchmark 到真實效用

傳統 benchmark 的假設與真實世界的差距：
- **獨立同分布（i.i.d.）的測試題** vs 真實任務是**連續的**，agent 會累積經驗
- **自動評估** vs 真實世界常需要與人類互動
- **單次成功率** vs 真實部署需要**可靠性**（pass^k 而非 pass@k）

---

## 6. 實作：用 lm-evaluation-harness 評估模型

```bash
pip install lm-eval
lm_eval --model hf \
    --model_args pretrained=meta-llama/Llama-3.1-8B-Instruct \
    --tasks mmlu,gsm8k,hellaswag \
    --num_fewshot 5 \
    --batch_size 8
```

自己寫一個 MMLU 評估（比較選項 logit）：

```python
@torch.no_grad()
def eval_mmlu_item(model, tok, question, choices, answer_idx):
    prompt = question + "\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", choices)) + "\nAnswer:"
    ids = tok(prompt, return_tensors="pt").input_ids
    logits = model(ids).logits[0, -1]                       # 下一個 token 的 logits
    option_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in "ABCD"]
    pred = int(torch.argmax(logits[option_ids]))
    return pred == answer_idx
```

---

## 重點整理

- 封閉式評估：自動評分（Accuracy、F1、EM、pass@k）；開放式評估：困難，需要語意指標、人類或 LLM 評審
- n-gram 指標（BLEU、ROUGE）只看表面重疊；BERTScore 用語意相似度
- **LLM-as-a-judge** 便宜、與人類一致性高，但有位置、冗長、自我偏好等偏差
- **Chatbot Arena** 用 Bradley–Terry / Elo 從兩兩比較中排名
- 陷阱：資料污染、統計顯著性、標註錯誤、捷徑；評估細節（提示格式）影響分數
- 趨勢：benchmark 飽和越來越快；評估重心轉向 agent 與真實世界效用

## 自我檢測

1. 為什麼類別極不平衡時不該只看 accuracy？
2. 某題取樣 $n = 10$ 個解， $c = 3$ 個正確，計算 pass@1 與 pass@5。
3. 列出 LLM-as-a-judge 的三種偏差與對應的緩解方式。
4. 什麼是資料污染？如何偵測或避免？
5. pass@k 與 pass^k 有何不同？為什麼 agent 評估更在意後者？
6. 為什麼同一個模型在不同論文中的 MMLU 分數可能差好幾個百分點？

<details>
<summary>參考答案</summary>

1. 模型可以只猜多數類別就得到很高的 accuracy，卻完全無法辨識少數類別；應看 per-class F1 或 macro-F1。
2. pass@1 $= 1 - \binom{7}{1}/\binom{10}{1} = 1 - 7/10 = 0.3$；pass@5 $= 1 - \binom{7}{5}/\binom{10}{5} = 1 - 21/252 \approx 0.917$。
3. 位置偏差（交換順序各評一次）、冗長偏差（長度控制迴歸、要求評審忽略長度）、自我偏好（使用不同家族的評審模型或多評審投票）。
4. 測試資料出現在訓練語料中；可用 n-gram 重疊檢查、測試模型能否逐字補完題目、比較原題與改寫題的表現；避免方式為使用訓練截止日期後的新資料或私有測試集。
5. pass@k： $k$ 次嘗試中**至少一次**成功；pass^k： $k$ 次嘗試**全部**成功。真實部署中 agent 每次都要可靠地完成任務，一致性比偶爾成功重要。
6. 提示格式、few-shot 數量與範例、評分方式（比較 logit vs 生成後解析）、選項 token 的處理（有無空白）等細節不同。

</details>

## 延伸閱讀

- Liang et al. (2022). *Holistic Evaluation of Language Models*
- Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*
- Bowman & Dahl (2021). *What Will it Take to Fix Benchmarking in Natural Language Understanding?*
- Shunyu Yao (2025). *The Second Half*（部落格文章）
- EleutherAI `lm-evaluation-harness`（GitHub）
