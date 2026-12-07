# 作業導讀（A1–A4 + Default Final Project）

> ⚠️ **學術誠信**：本頁只整理每份作業的**觀念、推導方向與常見陷阱**，不提供可直接繳交的解答。
> 作業內容每年變動，請以當年度官方說明為準。作業佔總成績 48%：A1 6%、A2 14%、A3 14%、A4 14%。

| 作業 | W25 主題 | W26 主題 | 對應筆記 |
|---|---|---|---|
| A1 | 詞向量入門 | 詞向量入門 | [01](../notes/01-word-vectors-word2vec.md)、[02](../notes/02-glove-and-evaluation.md) |
| A2 | 神經網路基礎、張量微分、依存句法分析 | 同左 | [00](../notes/00-math-prerequisites.md)、[03](../notes/03-neural-networks-backprop.md)、[04](../notes/04-dependency-parsing.md) |
| A3 | Seq2Seq + Attention + Subword 的 NMT | Self-attention 與 Transformer | [06](../notes/06-lstm-seq2seq-attention.md) / [07](../notes/07-transformers.md) |
| A4 | Transformer 自監督預訓練與微調 | LLM 基準測試與評估 | [08](../notes/08-pretraining.md) / [11](../notes/11-benchmarking-evaluation.md) |

---

## A1：探索詞向量

**形式**：Jupyter notebook（通常在 Colab 上執行）。

### Part 1：基於計數的詞向量
1. `distinct_words(corpus)`：建立排序後的詞彙表
   - 提示：用 set comprehension 把所有句子的詞攤平，再 `sorted`
2. `compute_co_occurrence_matrix(corpus, window_size)`：建立共現矩陣
   - 句子已加上 `<START>` / `<END>`；視窗不跨句子邊界
   - 注意：中心詞與自己不計數
3. `reduce_to_k_dim(M, k)`：用 `sklearn.decomposition.TruncatedSVD` 降維
   - 回傳 $U_k\Sigma_k$（`svd.fit_transform(M)` 的結果）
4. 畫 2D 散佈圖：觀察哪些詞聚在一起、哪些不符預期，並解釋原因

### Part 2：基於預測的詞向量（GloVe）
1. 載入預訓練 GloVe，用同樣方法降到 2D 並畫圖，比較與共現矩陣的差異
2. **多義詞**：找一個 top-10 相似詞中同時包含多種意義的詞
3. **同義詞與反義詞**：找出 $w_1, w_2, w_3$ 使 $w_1$ 與反義詞 $w_3$ 的餘弦距離**小於**與同義詞 $w_2$ 的距離，並解釋（提示：反義詞常出現在相似上下文中）
4. **類比**：用 `most_similar(positive=[...], negative=[...])` 解類比題，並找出錯誤的類比
5. **偏見分析**：觀察 `man : profession :: woman : ?` 的結果，討論偏見的來源與一種緩解方法

**常見陷阱**：
- 共現矩陣的索引要與 `distinct_words` 的順序一致（用 `word2ind` dict）
- 畫圖前要對向量做正規化（每列除以其範數），否則長度會主導分布

---

## A2：神經網路基礎與依存句法分析

### Part 1：理解 word2vec（書面推導）

這部分是**純數學推導**，請參考 [01 章 §5–6](../notes/01-word-vectors-word2vec.md)。典型題目：
1. 證明 naive-softmax 損失等於 $y$ 與 $\hat{y}$ 的交叉熵
2. 求 $\partial J/\partial v_c$，以 $y, \hat{y}, U$ 表示；並說明何時梯度為 0、為什麼減去這個梯度能讓 $v_c$ 更好
3. 求 $\partial J / \partial u_w$（分 $w = o$ 與 $w \ne o$ 討論）與 $\partial J / \partial U$
4. 求 sigmoid 的導數 $\sigma'(x) = \sigma(x)(1-\sigma(x))$
5. 推導 negative sampling 損失對 $v_c$、 $u_o$、 $u_k$ 的梯度；說明為何它比 naive softmax 有效率
6. 處理**負樣本重複**時的梯度（要用加總）
7. 一個視窗內所有上下文詞的總損失對 $U$、 $v_c$、 $v_w$（ $w\ne c$）的梯度

**技巧**：
- 先寫出 $J$ 對分數 $s = U^\top v_c$ 的梯度 $\hat{y} - y$，再用鏈鎖律
- 每個答案都檢查形狀： $\partial J/\partial v_c \in \mathbb{R}^d$、 $\partial J/\partial U \in \mathbb{R}^{d\times|V|}$
- 用 [`code/word2vec_numpy.py`](../code/word2vec_numpy.py) 中的梯度檢查驗證你的推導

### Part 2：神經依存剖析器

1. **手動模擬**：對指定句子填寫每一步的 stack、buffer、新增依存弧與轉移動作（參考 [04 章 §4.3](../notes/04-dependency-parsing.md)）
2. 說明 $n$ 個詞的句子需要幾步（ $2n$）
3. 實作 `PartialParse.__init__`、`parse_step`
4. 實作 `minibatch_parse`：
   - 用 `unfinished_parses = partial_parses[:]`（淺拷貝）
   - 每次取前 `batch_size` 個送進模型預測，執行一步，把已完成（buffer 空且 stack 只剩 ROOT）的移除
5. 實作 `ParserModel`：
   - 嵌入查找（題目通常要求**不用 `nn.Embedding`**，直接用索引 `self.embeddings[w]` 再 `view`）
   - 線性層（題目可能要求**不用 `nn.Linear`**，自己用 `nn.Parameter` + 矩陣乘法 + Xavier 初始化）
   - ReLU → Dropout → 輸出 logits（不要自己 softmax，交給 `CrossEntropyLoss`）
6. 實作訓練迴圈：`optimizer.zero_grad()` → 前向 → loss → `backward()` → `step()`
7. 在 dev set 上應達到約 **87–88 UAS** 以上
8. **錯誤分析**：判斷給定剖析錯誤的類型（介系詞片語附著、動詞片語附著、修飾語附著、並列附著），指出錯誤的弧與正確的弧

**常見陷阱**：
- LEFT-ARC 彈出的是 stack **倒數第二個**，RIGHT-ARC 彈出的是**最後一個**
- `minibatch_parse` 中不要在迭代 list 時直接修改同一個 list
- `model.train()` / `model.eval()` 切換（Dropout 行為不同）

---

## A3（W25）：神經機器翻譯（NMT）

**架構**參考 [06 章 §10](../notes/06-lstm-seq2seq-attention.md)：雙向 LSTM encoder + LSTMCell decoder + 乘法注意力 + combined output。

實作順序建議：
1. `ModelEmbeddings`：源語言與目標語言的嵌入層（注意 padding index）
2. `NMT.__init__`：宣告所有層並確認每個權重矩陣的形狀
3. `encode`：
   - `pack_padded_sequence` → LSTM → `pad_packed_sequence`
   - 初始解碼狀態：前後向最終狀態串接後經線性投影
   - 預先計算 `enc_hiddens_proj = att_projection(enc_hiddens)`（避免每步重算）
4. `decode`：每步把上一步的 combined output $o_{t-1}$ 與當前詞嵌入串接（input feeding），呼叫 `step`
5. `step`：LSTMCell → 注意力分數（`torch.bmm`）→ **mask padding 為 $-\infty$** → softmax → context → combined output
6. 書面題：
   - 為什麼要 mask padding？
   - 比較點積、乘法、加法注意力的優缺點
   - 分析翻譯錯誤的原因（罕見詞、語序、指代），提出改進
   - 計算 BLEU（手算小例子），討論 BLEU 的限制

**常見陷阱**：
- `torch.bmm` 需要三維張量：`(B, n, m) @ (B, m, p)`；記得 `unsqueeze` / `squeeze`
- encoder 的 `enc_hiddens` 要 `permute` 成 batch-first
- 訓練很久（數小時 GPU），先在小資料上確認 loss 會下降

---

## A3（W26）：Self-Attention 與 Transformer

依官方網頁描述，主題為 self-attention 與 Transformer。可預期的觀念題與實作重點（參考 [07 章](../notes/07-transformers.md)）：
- 注意力作為「軟查詢」：何時注意力分布會接近 one-hot？何時接近平均？
- 為什麼需要 multi-head？單頭在什麼情況下無法同時「複製」兩個向量的資訊？
- 為什麼要除以 $\sqrt{d_k}$（變異數推導）
- 位置編碼的必要性（排列等變）；RoPE 的相對位置性質
- 實作 causal self-attention（注意 mask 的方向）、Transformer block（Pre-Norm + 殘差）
- 用 [`code/transformer_numpy.py`](../code/transformer_numpy.py) 的測試思路驗證自己的實作

---

## A4（W25）：預訓練與微調（minGPT）

參考 [08 章 §5](../notes/08-pretraining.md)。
1. 先**不預訓練**，直接在「人名 → 出生地」資料上微調 → dev 準確率很低（幾乎等於猜「最常見地點」的基準）
2. 實作 **span corruption** 資料集（隨機截斷、遮罩一段、重排成 `prefix + MASK + suffix + MASK + masked_content + pad`）
3. 在 Wikipedia 文本上預訓練 → 再微調 → 準確率明顯提升
4. 實作注意力變體（例如 RoPE）並比較
5. 書面題：為什麼預訓練能幫助？預訓練模型產生「看似合理但錯誤」的出生地有何風險？

**常見陷阱**：
- span corruption 的長度與遮罩位置要依題目指定的隨機規則，否則 autograder 會不一致
- 記得設定 `block_size`、比較時用相同隨機種子

---

## A4（W26）：LLM 基準測試與評估

參考 [11 章](../notes/11-benchmarking-evaluation.md)。可預期的內容：
- 在封閉式 benchmark（如多選題）上評估 LLM：比較「選項 logit」與「生成後解析」兩種方法
- 理解評估細節（提示格式、few-shot 數量）對分數的影響
- 開放式生成的評估：LLM-as-a-judge 的偏差（位置、冗長）與緩解
- 資料污染的偵測思路
- 統計顯著性：bootstrap 信賴區間

---

## Default Final Project：極簡 GPT-2

參考 [07 章 §7](../notes/07-transformers.md) 與 [16 章](../notes/16-final-project-tips.md)。
1. 實作 GPT-2 的核心元件（注意力、Transformer layer、模型前向），載入官方預訓練權重並通過與參考實作的數值比對
2. 實作 Adam 優化器（依官方提示，可能需要自己寫）
3. 下游任務微調：分類任務（取最後一個 token 的隱藏狀態接分類頭）與生成任務
4. **延伸**（拿高分的關鍵）：LoRA、多任務學習、對比學習、更好的解碼、DPO……

**常見陷阱**：
- GPT-2 的權重格式（Conv1D，權重是轉置的）與 `nn.Linear` 不同
- attention mask 要同時處理 causal 與 padding
- 生成任務記得用 `model.eval()` 與 `torch.no_grad()`
