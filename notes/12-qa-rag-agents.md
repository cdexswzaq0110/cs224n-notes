# 12 問答、檢索增強生成（RAG）與 Agent

> 對應講次：W25 Lecture 13「Question Answering and Knowledge」、W25 客座 Sewon Min「A Retrieval-based LM at Scale」；W26 Lecture 10「Agents, Tool Use, and RAG」
> 核心論文：Rajpurkar et al. (2016) *SQuAD*；Seo et al. (2017) *BiDAF*；Chen et al. (2017) *Reading Wikipedia to Answer Open-Domain Questions*（DrQA）；Karpukhin et al. (2020) *Dense Passage Retrieval*；Guu et al. (2020) *REALM*；Lewis et al. (2020) *RAG*；Liu et al. (2023) *Lost in the Middle*；Yao et al. (2023) *ReAct*；Schick et al. (2023) *Toolformer*；Su et al. (2024) *Language Agents: Foundations, Prospects, and Risks*

## 學習目標

- 了解問答（QA）任務的類型與 SQuAD 抽取式 QA
- 理解 BiDAF 與 BERT 如何做抽取式 QA
- 掌握開放領域 QA 的 retriever–reader 架構，以及稀疏（BM25）與稠密（DPR）檢索
- 理解 RAG 的數學形式、REALM，以及長上下文的「Lost in the Middle」現象
- 理解 Agent 的基本迴圈：ReAct、工具使用（Toolformer、function calling）

---

## 1. 問答（Question Answering）

### 1.1 任務分類

| 面向 | 類型 |
|---|---|
| 資訊來源 | 文字段落、網頁全文、知識庫（KB）、表格、圖片 |
| 問題類型 | 事實型 vs 非事實型、開放領域 vs 封閉領域、簡單 vs 組合（multi-hop） |
| 答案形式 | 一段文字（span）、段落、清單、是/否 |

### 1.2 SQuAD（Stanford Question Answering Dataset）

- 100K 個（段落, 問題, 答案）三元組，段落來自 Wikipedia
- **答案是段落中的一段連續文字（span）** → 抽取式 QA
- 評估：**Exact Match（EM）** 與 **token-level F1**（與 3 個人工答案中最好的比較，忽略標點與冠詞）
- SQuAD 2.0 加入**無法回答的問題**，模型要學會說「沒有答案」

```
段落：Private schools, also known as independent schools, non-governmental,
      or nongovernmental schools, are not administered by local, state or
      national governments ...
問題：Along with non-governmental and nonstate schools, what is another
      name for private schools?
答案：independent schools
```

---

## 2. 抽取式 QA 模型

### 2.1 問題形式化

給定段落 $C = (c_1, \dots, c_N)$、問題 $Q = (q_1, \dots, q_M)$，預測答案的**起點** $s$ 與**終點** $e$（ $1 \le s \le e \le N$）。

### 2.2 BiDAF（Bidirectional Attention Flow，Seo et al. 2017）

2017 年左右最具代表性的 QA 架構：

1. **編碼層**：字元嵌入（CNN）+ 詞嵌入（GloVe）→ 雙向 LSTM，得到 $c_i, q_j \in \mathbb{R}^{2H}$
2. **注意力流層（核心）**：計算相似度矩陣

$$
S_{ij} = w_{\text{sim}}^\top [c_i; q_j; c_i \odot q_j] \in \mathbb{R}
$$

   - **Context-to-Query（C2Q）注意力**：每個段落詞關注最相關的問題詞

$$
\alpha_i = \text{softmax}(S_{i,:}) \in \mathbb{R}^M, \qquad a_i = \sum_j \alpha_{ij} q_j
$$

   - **Query-to-Context（Q2C）注意力**：哪些段落詞與問題中**某個**詞最相關

$$
\beta = \text{softmax}\left(\max_j S_{:, j}\right) \in \mathbb{R}^N, \qquad c' = \sum_i \beta_i c_i
$$

   - 輸出 $g_i = [c_i; a_i; c_i \odot a_i; c_i \odot c'] \in \mathbb{R}^{8H}$

3. **建模層**：兩層雙向 LSTM，建模段落詞之間的互動
4. **輸出層**：

$$
p_{\text{start}} = \text{softmax}(w_{\text{start}}^\top [g_i; m_i]), \qquad p_{\text{end}} = \text{softmax}(w_{\text{end}}^\top [g_i; m'_i])
$$

### 2.3 BERT 做抽取式 QA

簡單得驚人：

```
輸入：[CLS] 問題 [SEP] 段落 [SEP]
```

只需學兩個向量 $w_{\text{start}}, w_{\text{end}} \in \mathbb{R}^H$：

$$
p_{\text{start}}(i) = \text{softmax}_i(w_{\text{start}}^\top h_i), \qquad p_{\text{end}}(i) = \text{softmax}_i(w_{\text{end}}^\top h_i)
$$

損失 $= -\log p_{\text{start}}(s^\ast) - \log p_{\text{end}}(e^\ast)$。推論時找使 $p_{\text{start}}(i)\cdot p_{\text{end}}(j)$ 最大且 $i \le j \le i + L_{\max}$ 的 span。

BERT-large 在 SQuAD 1.1 上的 F1 超越了人類基準（約 91.2），後續模型更高。

**BiDAF vs BERT**：BiDAF 用 LSTM + 段落-問題間的雙向注意力；BERT 的 self-attention 本身就涵蓋了「段落↔問題」與「段落↔段落」的所有注意力，並經過大規模預訓練。

### 2.4 抽取式 QA 模型的弱點

**對抗樣本**（Jia & Liang 2017）：在段落末加入與問題詞彙相似但無關的句子，模型就會被誤導。表示模型很多時候是在做「詞彙匹配」而非真正的理解。

---

## 3. 開放領域問答（Open-domain QA）

**不給段落**，只給問題，答案要從大型語料庫（如整個 Wikipedia）中找。

### 3.1 Retriever–Reader 架構（DrQA，Chen et al. 2017）

```
問題 ─→ [Retriever] ─→ Top-k 段落 ─→ [Reader] ─→ 答案
          從 5M 篇文章中檢索          抽取式 QA 模型
```

$$
f_{\text{retriever}}: Q \to (P_1, \dots, P_k), \qquad f_{\text{reader}}: (Q, \lbrace P_i\rbrace) \to A
$$

DrQA 的 retriever 是 TF-IDF + bigram hashing。

### 3.2 稀疏檢索：TF-IDF 與 BM25

$$
\text{BM25}(q, d) = \sum_{t\in q}\text{IDF}(t)\cdot\frac{f(t, d)\thinspace(k_1 + 1)}{f(t,d) + k_1\left(1 - b + b\frac{|d|}{\text{avgdl}}\right)}
$$

- $f(t, d)$：詞 $t$ 在文件 $d$ 中的頻率； $k_1 \approx 1.2$、 $b \approx 0.75$
- 優點：快、不需訓練、對罕見詞（人名、專有名詞）精確匹配強
- 缺點：無法處理同義詞（「汽車」vs「轎車」）

### 3.3 稠密檢索：DPR（Dense Passage Retrieval，Karpukhin et al. 2020）

**雙編碼器（bi-encoder）**：問題與段落各用一個 BERT 編碼成向量，以內積衡量相關性：

$$
\text{sim}(q, p) = E_Q(q)^\top E_P(p)
$$

**訓練**：對比學習（contrastive learning），使用 **in-batch negatives**——同一個 batch 中其他問題的正確段落當作負樣本：

$$
\mathcal{L} = -\log\frac{\exp(\text{sim}(q_i, p_i^+))}{\exp(\text{sim}(q_i, p_i^+)) + \sum_{j}\exp(\text{sim}(q_i, p_{j}^-))}
$$

再加上 BM25 找出的「難負樣本（hard negatives）」——BM25 分數高但不含答案的段落。

**推論**：段落向量可**預先計算並建索引**（如 FAISS），檢索 = 最大內積搜尋（MIPS），可在數百萬段落中毫秒級完成。

結果：DPR 在多個 QA 資料集上的 top-20 檢索準確率比 BM25 高 9–19 個百分點。

**Bi-encoder vs Cross-encoder**：
| | Bi-encoder | Cross-encoder |
|---|---|---|
| 做法 | 分別編碼 q、p，算內積 | 把 [q; p] 一起輸入 BERT 打分 |
| 速度 | 快（段落向量可預先算） | 慢（每對都要跑一次） |
| 準確度 | 較低 | 較高 |
| 用途 | 第一階段召回 | 第二階段**重排序（reranking）** |

### 3.4 閉卷 QA：知識在參數裡

不檢索，直接問 LLM（T5、GPT）：模型越大，閉卷 QA 越好。但：
- 知識可能過時
- 會**幻覺（hallucination）**
- 無法提供出處
- 難以更新或刪除特定知識

👉 結合兩者：**檢索增強**

---

## 4. 檢索增強的語言模型

### 4.1 REALM（Guu et al. 2020）

**在預訓練階段就加入檢索**：MLM 預測被遮掉的詞時，先檢索相關文件作為額外上下文。

$$
p(y \mid x) = \sum_{z\in\mathcal{Z}} p(y \mid z, x)\thinspace p(z\mid x), \qquad p(z \mid x) = \frac{\exp(f(x, z))}{\sum_{z'}\exp(f(x, z'))}
$$

- 檢索器與語言模型**端到端聯合訓練**：若檢索到的文件 $z$ 幫助預測 $y$，就提高 $p(z\mid x)$
- 困難：文件嵌入會隨檢索器更新而過時，需要**非同步地定期重建索引**

### 4.2 RAG（Retrieval-Augmented Generation，Lewis et al. 2020）

把 DPR 檢索器與 BART 生成器結合，**檢索到的文件作為隱變數**：

**RAG-Sequence**（整個答案用同一份文件）：

$$
p(y \mid x) \approx \sum_{z\in\text{top-}k(p(\cdot\mid x))} p_\eta(z\mid x)\prod_{i} p_\theta(y_i \mid x, z, y_{1:i-1})
$$

**RAG-Token**（每個 token 可用不同文件）：

$$
p(y\mid x) \approx \prod_{i}\sum_{z\in\text{top-}k} p_\eta(z\mid x)\thinspace p_\theta(y_i\mid x, z, y_{1:i-1})
$$

只微調問題編碼器與生成器，文件編碼器固定（不需重建索引）。

### 4.3 現代 RAG：In-Context RALM

LLM 時代最常見的做法反而最簡單（Ram et al. 2023 *In-Context Retrieval-Augmented Language Models*）：**直接把檢索到的文件貼進提示**，不修改模型。

```
[系統] 請根據以下參考資料回答問題，並標註引用來源。若資料中沒有答案，請說不知道。
[參考資料 1] ...
[參考資料 2] ...
[問題] ...
```

### 4.4 RAG 系統的完整流程

```
離線：文件 → 切塊（chunking，如 512 tokens、重疊 50）→ 嵌入模型 → 向量資料庫
線上：問題 → (查詢改寫) → 混合檢索（BM25 + 稠密）→ 重排序（cross-encoder）
            → 組合提示 → LLM 生成 → (引用驗證)
```

設計重點：
- **切塊大小**：太小缺乏上下文，太大稀釋相關性
- **混合檢索**：稀疏 + 稠密互補
- **評估**：檢索品質（Recall@k、MRR）與生成品質（忠實度 faithfulness、答案相關性）分開評

### 4.5 Lost in the Middle（Liu et al. 2023）

把正確答案所在的文件放在提示中的不同位置，發現：
- 答案在**開頭或結尾**時表現最好
- 在**中間**時表現明顯下降（呈 U 形曲線）
- 即使是宣稱支援長上下文的模型也一樣

**啟示**：長上下文 ≠ 能有效使用長上下文；RAG 時應把最相關的文件放在開頭或結尾，且檢索品質比塞更多文件重要。

### 4.6 大規模檢索式 LM（Sewon Min 客座）

**Nonparametric LM** 的觀點：把知識存在**外部資料庫**（datastore）而非參數中。
- **Scaling datastore**（Shao et al. 2024 *Scaling Retrieval-Based Language Models with a Trillion-Token Datastore*）：擴大 datastore 到 1.4T tokens，**小模型 + 大 datastore 可以勝過大模型**；datastore 擴展帶來的改進在 compute-optimal 意義上很划算
- **SILO**（Min et al. 2024）：參數只用**低法律風險**的資料（公有領域、寬鬆授權）訓練，高風險資料（版權書籍、新聞）放在推論時的 datastore 中——可隨時移除，且能提供資料歸屬（attribution）
- 優點：可更新、可刪除、可歸因、降低幻覺

---

## 5. Agent 與工具使用

### 5.1 什麼是語言 Agent？

**Agent**：能感知環境、做出決策、採取行動以達成目標的系統。**語言 agent** 以 LLM 為核心，用語言進行推理與行動（Su et al. 2024）。

```
       ┌─────────────────────────────────────┐
       │              LLM（大腦）              │
       │   推理（reasoning）  規劃（planning）   │
       └───────┬──────────────────▲──────────┘
         行動（action）       觀察（observation）
               ▼                  │
       ┌─────────────────────────────────────┐
       │  環境：工具 / API / 網頁 / 程式碼執行  │
       │        / 檔案系統 / 其他 agent        │
       └─────────────────────────────────────┘
               ＋ 記憶（memory）：短期（上下文）、長期（外部儲存）
```

### 5.2 ReAct（Yao et al. 2023）：推理 + 行動

交錯產生 **Thought（推理）**、**Action（行動）**、**Observation（觀察）**：

```
問題：除了 Apple Remote，還有什麼裝置可以控制 Apple Remote 原本設計要搭配的程式？

Thought 1: 我需要搜尋 Apple Remote，找出它原本設計搭配的程式。
Action 1: Search[Apple Remote]
Observation 1: Apple Remote 是 Apple 於 2005 年推出的遙控器……原本設計用來控制 Front Row 媒體中心程式……
Thought 2: Apple Remote 原本搭配 Front Row。接下來搜尋 Front Row，看還有什麼可以控制它。
Action 2: Search[Front Row (software)]
Observation 2: Front Row 是……可以用 Apple Remote 或鍵盤功能鍵控制。
Thought 3: 所以答案是鍵盤功能鍵。
Action 3: Finish[keyboard function keys]
```

- **只推理（CoT）**：容易幻覺，無法取得外部資訊
- **只行動（Act-only）**：缺乏規劃，不知道下一步要做什麼
- **ReAct**：推理引導行動，觀察修正推理；在 HotpotQA、FEVER、ALFWorld、WebShop 上都優於兩者

### 5.3 Toolformer（Schick et al. 2023）：自學使用工具

讓 LM **自監督地**學會何時、如何呼叫 API（計算機、QA 系統、搜尋引擎、翻譯、日曆）：
1. 用 few-shot 提示讓模型在文本中**取樣可能的 API 呼叫位置**：`[Calculator(400/1400) → 0.29]`
2. 執行 API 呼叫，取得結果
3. **過濾**：只保留「插入 API 結果後，後續 token 的損失**降低**」的呼叫
4. 在保留的資料上微調

結果：6.7B 的 GPT-J 在多個任務上勝過 175B 的 GPT-3。

### 5.4 現代工具使用：Function Calling

現今 LLM API 原生支援工具呼叫：開發者用 JSON Schema 描述工具，模型輸出結構化的呼叫請求：

```python
tools = [{
    "name": "get_weather",
    "description": "取得指定城市目前的天氣",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "城市名稱，例如 台北"}},
        "required": ["city"],
    },
}]

def agent_loop(user_msg, llm, tool_impls, max_steps=10):
    messages = [{"role": "user", "content": user_msg}]
    for _ in range(max_steps):
        resp = llm(messages=messages, tools=tools)
        messages.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:                        # 沒有要呼叫工具 → 最終答案
            return resp
        results = [{"type": "tool_result", "tool_use_id": c.id,
                    "content": str(tool_impls[c.name](**c.input))} for c in calls]
        messages.append({"role": "user", "content": results})
```

**Model Context Protocol（MCP）**：標準化 LLM 應用與外部工具/資料來源之間連接方式的開放協定。

### 5.5 Agent 的挑戰與風險

- **錯誤累積**：多步任務中每步的小錯誤會累積
- **長期規劃**能力有限
- **評估困難**：見第 11 章 SWE-bench、τ-bench
- **安全風險**：
  - **提示注入（prompt injection）**：網頁或文件中藏有惡意指令，誘導 agent 執行非預期動作
  - 不可逆動作（刪除檔案、轉帳、發送郵件）需要人類確認
  - 權限最小化原則

---

## 重點整理

- 抽取式 QA：預測答案 span 的起點與終點；BiDAF（雙向注意力流）→ BERT（只需兩個向量）
- 開放領域 QA：retriever + reader；稀疏（BM25）擅長精確匹配，稠密（DPR）擅長語意匹配
- DPR：雙編碼器 + in-batch negatives 對比學習；cross-encoder 用於重排序
- REALM 在預訓練中加入檢索；RAG 把文件當隱變數邊際化；現代做法常直接把檢索結果放進提示
- Lost in the Middle：LLM 對長上下文中段資訊的利用較差
- Agent = LLM + 推理 + 行動 + 觀察 + 記憶；ReAct 交錯推理與行動；Toolformer 自監督學習工具使用
- 安全：提示注入、不可逆動作需確認

## 自我檢測

1. BERT 做 SQuAD 時需要學哪些新參數？推論時如何找出答案 span？
2. In-batch negatives 為什麼能提高訓練效率？
3. 什麼時候用 BM25 會比 DPR 好？
4. RAG-Sequence 與 RAG-Token 的差別是什麼？
5. 根據 Lost in the Middle，設計 RAG 提示時要注意什麼？
6. Toolformer 如何決定一個 API 呼叫是否「有用」？
7. ReAct 相較於純 CoT 有什麼優勢？

<details>
<summary>參考答案</summary>

1. 只需 $w_{\text{start}}, w_{\text{end}}\in\mathbb{R}^H$；推論時找 $i \le j$（且長度有限）使 $p_{\text{start}}(i)\thinspace p_{\text{end}}(j)$ 最大的 span。
2. 一個 batch 的 $B$ 個問題與段落編碼一次，就得到 $B\times B$ 個相似度，每個問題有 $B-1$ 個免費的負樣本，不需額外編碼。
3. 查詢含罕見專有名詞、型號、程式碼識別字等需要精確字面匹配時；或沒有領域內訓練資料時（BM25 不需訓練、跨領域較穩定）。
4. RAG-Sequence 假設整個輸出序列依賴同一份文件，在序列層級對文件做邊際化；RAG-Token 在每個 token 都對文件邊際化，可以綜合多份文件的資訊。
5. 把最相關的文件放在開頭（或結尾）；不要塞太多低相關文件；先用重排序提高前幾名的品質。
6. 比較「插入 API 呼叫與結果」與「不插入（或只插入呼叫不插入結果）」時，模型對後續 token 的加權交叉熵損失；若降低超過門檻，則保留。
7. 可以透過行動取得外部真實資訊，減少幻覺；觀察結果能修正錯誤的推理，並且推理軌跡可解釋、可除錯。

</details>

## 延伸閱讀

- Chen & Yih (2020). *Open-Domain Question Answering*（ACL tutorial）
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
- Asai et al. (2023). *Retrieval-based Language Models and Applications*（ACL tutorial）
- Anthropic (2024). *Building Effective Agents*（部落格）
- Lilian Weng (2023). *LLM Powered Autonomous Agents*（部落格）
