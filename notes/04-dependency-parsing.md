# 04 依存句法分析（Dependency Parsing）

> 對應講次：W25 Lecture 4「Dependency Parsing」（W26 無獨立講次，但作業 A2 仍包含）
> 核心論文：Nivre (2004) *Incrementality in Deterministic Dependency Parsing*；Chen & Manning (2014) *A Fast and Accurate Dependency Parser using Neural Networks*；Andor et al. (2016) *Globally Normalized Transition-Based Neural Networks*
> 教科書：Jurafsky & Martin Chapter 19（Dependency Parsing）

## 學習目標

- 區分成分句法（constituency）與依存句法（dependency）
- 理解句法歧義（介系詞片語附著、並列範圍等）為何讓剖析困難
- 掌握**轉移式剖析**（transition-based parsing）的 arc-standard 系統，能手動模擬
- 理解 Chen & Manning (2014) 的神經依存剖析器架構（作業 A2 要實作）
- 會計算 UAS / LAS

---

## 1. 句子的語言結構

### 1.1 成分句法（Constituency / Phrase-structure Grammar）

把詞組成越來越大的**片語**，可用上下文無關文法（CFG）描述：

```
S  → NP VP
NP → Det (Adj)* N (PP)
VP → V NP (PP)
PP → P NP

(S (NP the cat) (VP sat (PP on (NP the mat))))
```

### 1.2 依存句法（Dependency Structure）

描述**詞與詞之間**的依存關係：一個詞（**依存詞，dependent / modifier**）依附於另一個詞（**核心詞，head / governor**）。

例句：**The cat sat on the mat**，"sat" 是整句的根（ROOT → sat）。
依存弧（head → dependent）：
- sat → cat（nsubj，名詞主語）
- cat → The（det，限定詞）
- sat → mat（obl，間接修飾）
- mat → on（case，格標記）
- mat → the（det）

### 1.3 依存結構的性質

- 每個詞**恰好有一個 head**（ROOT 除外）
- 構成一棵以 ROOT 為根的**樹**：連通、無環
- **投射性（projectivity）**：把詞按順序排在一條線上，弧畫在上方時**沒有交叉**
  - 英文大多是投射的；但如 "Who did Bill buy the coffee from yesterday?" 會產生非投射結構
  - Arc-standard 只能產生投射樹

### 1.4 Universal Dependencies（UD）

跨語言統一的依存標註規範與樹庫（treebank），目前涵蓋 100+ 種語言，包括繁體中文（UD_Chinese-GSD）。常見關係標籤：

| 標籤 | 意義 | 例子 |
|---|---|---|
| nsubj | 名詞主語 | **John** eats |
| obj | 直接受詞 | eats **apples** |
| iobj | 間接受詞 | gave **him** a book |
| det | 限定詞 | **the** cat |
| amod | 形容詞修飾 | **red** apple |
| nmod / obl | 名詞性修飾 / 間接修飾 | sat on the **mat** |
| case | 格標記（介系詞） | **on** the mat |
| advmod | 副詞修飾 | runs **quickly** |
| compound | 複合詞 | **bank** account |
| conj / cc | 並列 / 並列連詞 | apples **and** **oranges** |

---

## 2. 為什麼需要句法結構？句法歧義

人類靠結構理解語言；模型也需要知道「誰修飾誰」才能正確理解語意。

### 2.1 介系詞片語附著歧義（PP attachment）

> Scientists count whales **from space**.

- 「從太空中」修飾 count（科學家從太空數鯨魚）✅
- 「從太空中」修飾 whales（來自太空的鯨魚）😂

一個句子有 $k$ 個介系詞片語時，可能的附著方式數量是 **Catalan 數** $C_n = \frac{(2n)!}{(n+1)!\thinspace n!}$，呈指數成長。

### 2.2 並列範圍歧義（Coordination scope）

> Shuttle veteran and longtime NASA executive Fred Gregory appointed to board.

一個人還是兩個人？

### 2.3 形容詞/副詞修飾歧義

> Students get first hand job experience.

"first hand" 修飾 experience，還是 "first" 修飾 "hand job"？

### 2.4 動詞片語附著歧義

> Mutilated body washes up on Rio beach **to be used for Olympics beach volleyball**.

---

## 3. 依存剖析的方法

| 方法 | 代表 | 特色 |
|---|---|---|
| 動態規劃 | Eisner (1996) | $O(n^3)$ |
| 圖演算法（Graph-based） | McDonald et al. (2005) MSTParser；Dozat & Manning (2017) Biaffine | 對所有可能弧打分，找最大生成樹 |
| 約束滿足 | Karlsson (1990) | 消去不滿足約束的弧 |
| **轉移式（Transition-based）** | Nivre (2003) MaltParser；**Chen & Manning (2014)** | 貪婪地由左到右做 shift/reduce 決策， $O(n)$ |

---

## 4. 轉移式剖析：Arc-standard 系統

### 4.1 組態（Configuration）

- **堆疊（stack） $\sigma$**：一開始只有 `[ROOT]`
- **緩衝區（buffer） $\beta$**：一開始是整個句子 $w_1, \dots, w_n$
- **依存弧集合 $A$**：一開始為空

### 4.2 三種轉移動作

| 動作 | 前 | 後 | 說明 |
|---|---|---|---|
| **SHIFT** | $\sigma, w_i \mid \beta, A$ | $\sigma \mid w_i, \beta, A$ | 把 buffer 第一個詞移到 stack 頂端 |
| **LEFT-ARC $_r$** | $\sigma \mid w_i \mid w_j, \beta, A$ | $\sigma \mid w_j, \beta, A \cup \lbrace r(w_j, w_i)\rbrace$ | stack 頂端第二個詞 $w_i$ 成為頂端 $w_j$ 的依存詞，彈出 $w_i$ |
| **RIGHT-ARC $_r$** | $\sigma \mid w_i \mid w_j, \beta, A$ | $\sigma \mid w_i, \beta, A \cup \lbrace r(w_i, w_j)\rbrace$ | stack 頂端 $w_j$ 成為 $w_i$ 的依存詞，彈出 $w_j$ |

**終止條件**：buffer 為空，且 stack 只剩 `[ROOT]`。

一個 $n$ 個詞的句子恰好需要 **$2n$ 步**（每個詞 SHIFT 一次 + 被某個 ARC 彈出一次）。

### 4.3 手動模擬範例

句子：**I ate fish**（正確剖析：ate → I（nsubj）、ate → fish（obj）、ROOT → ate）

| 步驟 | Stack | Buffer | 動作 | 新增的弧 |
|---|---|---|---|---|
| 0 | [ROOT] | [I, ate, fish] | 初始 | |
| 1 | [ROOT, I] | [ate, fish] | SHIFT | |
| 2 | [ROOT, I, ate] | [fish] | SHIFT | |
| 3 | [ROOT, ate] | [fish] | LEFT-ARC | ate → I（nsubj） |
| 4 | [ROOT, ate, fish] | [] | SHIFT | |
| 5 | [ROOT, ate] | [] | RIGHT-ARC | ate → fish（obj） |
| 6 | [ROOT] | [] | RIGHT-ARC | ROOT → ate（root） |

共 6 步 = $2 \times 3$ ✅。

> 📝 **作業 A2 的題目**就是要你手動填寫類似的表格（句子 "I attended lectures in the NLP class"），然後實作 `PartialParse` 類別的 `parse_step` 與 `minibatch_parse`。

### 4.4 如何選擇動作？

每一步用**分類器**預測下一個動作。可能的類別：SHIFT + LEFT-ARC × $|R|$ + RIGHT-ARC × $|R|$，共 $2|R|+1$ 類（ $|R|$ 為關係標籤數）；只預測無標籤剖析時則是 3 類。

**MaltParser（Nivre 2003）**：用 SVM 等傳統分類器，配上人工特徵：

```
特徵例：s1.word = "good" ∧ s1.pos = JJ
       s2.word = "has" ∧ s2.pos = VBZ ∧ s1.word = "good"
       lc(s2).pos = PRP ...
```

問題：
1. 特徵**極度稀疏**
2. **不完整**：人工設計難以涵蓋所有有用組合
3. **計算昂貴**：超過 95% 的剖析時間花在特徵計算上

---

## 5. 神經依存剖析器（Chen & Manning 2014）

### 5.1 核心想法

用**稠密向量**表示詞、詞性（POS tag）與依存標籤，再用神經網路自動學習特徵組合。

### 5.2 特徵抽取

從當前組態中取出：
- **詞（18 個）**：stack 與 buffer 前 3 個詞、stack 前兩個詞的最左/右（第二左/右）子節點、最左左/最右右子節點
- **詞性（18 個）**：上述對應詞的 POS tag
- **弧標籤（12 個）**：子節點的依存標籤

每個都查 embedding 表（詞、POS、標籤各一張），串接成輸入向量：

$$
x = [x^w; x^t; x^l] \in \mathbb{R}^{(18+18+12)\cdot d}
$$

> 作業 A2 的簡化版只使用詞特徵（約 36 個 feature），由 `parser_utils.py` 抽好。

### 5.3 模型架構

$$
\begin{aligned}
h &= \text{ReLU}(x W + b_1) \quad (\text{原論文用 cube 激活 } (\cdot)^3) \cr
l &= h U + b_2 \cr
\hat{y} &= \text{softmax}(l)
\end{aligned}
$$

以交叉熵訓練。訓練資料來自「**oracle**」：給定正確的樹，可以確定性地算出每一步正確的動作。

### 5.4 結果（Penn Treebank，英文）

| 剖析器 | UAS | LAS | 速度（句/秒） |
|---|---|---|---|
| MaltParser | 89.8 | 87.2 | 469 |
| MSTParser | 91.4 | 88.1 | 10 |
| TurboParser | 92.3 | 89.6 | 8 |
| **C & M 2014** | **92.0** | **89.7** | **654** |

又快又準！後續發展：
- **SyntaxNet / Parsey McParseface**（Andor et al. 2016）：更大網路、beam search、全域正規化（CRF 風格）→ 94.6 UAS
- **Biaffine parser**（Dozat & Manning 2017）：圖式剖析 + BiLSTM + biaffine 打分 → 95.7 UAS

### 5.5 Biaffine 打分（圖式剖析的代表）

對每對詞 $(i, j)$，以 BiLSTM 表示 $r_i$ 得到 head 表示 $h_i^{(\text{arc-head})}$ 與 dependent 表示 $h_j^{(\text{arc-dep})}$：

$$
s_{ij} = {h_j^{(\text{dep})}}^\top W\thinspace h_i^{(\text{head})} + {h_i^{(\text{head})}}^\top b
$$

每個詞選分數最高的 head（或用 MST 演算法保證是樹）。

---

## 6. 評估：UAS 與 LAS

- **UAS（Unlabeled Attachment Score）**：head 預測正確的詞的比例
- **LAS（Labeled Attachment Score）**：head **且**依存標籤都正確的比例

例：5 個詞，4 個 head 對、其中 2 個標籤也對 → UAS = 80%、LAS = 40%。

---

## 7. 程式實作：PartialParse 的骨架

```python
class PartialParse:
    def __init__(self, sentence):
        self.sentence = sentence
        self.stack = ["ROOT"]
        self.buffer = list(sentence)
        self.dependencies = []          # (head, dependent) 的 list

    def parse_step(self, transition):
        if transition == "S":
            self.stack.append(self.buffer.pop(0))
        elif transition == "LA":
            dependent = self.stack.pop(-2)
            self.dependencies.append((self.stack[-1], dependent))
        elif transition == "RA":
            dependent = self.stack.pop()
            self.dependencies.append((self.stack[-1], dependent))

    def parse(self, transitions):
        for t in transitions:
            self.parse_step(t)
        return self.dependencies
```

`minibatch_parse` 的思路：維護一批「未完成」的 PartialParse，每次把它們一起送進模型預測動作（batch 推論），執行一步後移除已完成的。**注意**：移除時要用淺拷貝的 list（`unfinished = partial_parses[:]`），不要邊迭代邊修改原 list。

PyTorch 模型骨架：

```python
class ParserModel(nn.Module):
    def __init__(self, embeddings, n_features=36, hidden_size=200, n_classes=3, dropout=0.5):
        super().__init__()
        self.embeddings = nn.Parameter(torch.tensor(embeddings))  # (V, d)
        d = embeddings.shape[1]
        self.embed_to_hidden = nn.Linear(n_features * d, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.hidden_to_logits = nn.Linear(hidden_size, n_classes)
        nn.init.xavier_uniform_(self.embed_to_hidden.weight)
        nn.init.xavier_uniform_(self.hidden_to_logits.weight)

    def forward(self, w):                       # w: (B, n_features) 詞索引
        x = self.embeddings[w].view(w.shape[0], -1)   # (B, n_features * d)
        h = torch.relu(self.embed_to_hidden(x))
        return self.hidden_to_logits(self.dropout(h)) # logits，交給 CrossEntropyLoss
```

> 作業通常要求你**不使用** `nn.Embedding` 與 `nn.Linear`，而是自己用索引與矩陣乘法實作，以加深理解。

---

## 重點整理

- 依存句法：詞 → 詞的有向弧（head → dependent），形成以 ROOT 為根的樹
- 句法歧義（PP 附著、並列範圍）讓剖析困難，可能的剖析數呈指數成長
- Arc-standard：SHIFT / LEFT-ARC / RIGHT-ARC， $n$ 個詞恰好 $2n$ 步， $O(n)$ 時間
- Chen & Manning 2014：稠密 embedding（詞 + POS + 標籤）+ 一層隱藏層 → 又快又準
- 圖式剖析（Biaffine）對所有詞對打分，準確度更高
- 評估：UAS（只看 head）、LAS（head + 標籤）

## 自我檢測

1. 為什麼 arc-standard 剖析一個 $n$ 詞句子需要恰好 $2n$ 步？
2. 手動剖析 "John saw Mary"（ROOT → saw，saw → John，saw → Mary）。
3. 傳統特徵式剖析器的三個主要問題是什麼？神經剖析器如何解決？
4. 什麼是非投射依存？arc-standard 能處理嗎？
5. 若剖析器在一個句子中做錯一個早期決策，會發生什麼事？（提示：誤差傳遞）

<details>
<summary>參考答案</summary>

1. 每個詞都要被 SHIFT 進 stack 一次，並在成為某個詞的依存詞時被 ARC 彈出一次（ROOT 不需要），共 $n + n = 2n$。
2. SHIFT（[ROOT, John]）→ SHIFT（[ROOT, John, saw]）→ LEFT-ARC（saw→John）→ SHIFT（[ROOT, saw, Mary]）→ RIGHT-ARC（saw→Mary）→ RIGHT-ARC（ROOT→saw）。
3. 稀疏、不完整、計算昂貴。神經剖析器用稠密 embedding 共享統計強度、讓網路自動學習特徵組合、並以矩陣運算加速（可預先計算常見詞的隱藏層貢獻）。
4. 依存弧畫在句子上方會交叉的結構；arc-standard 無法產生，需要 swap 動作或圖式剖析。
5. 貪婪剖析無法回頭修正，錯誤會連帶影響後續決策（error propagation）。解法：beam search、動態 oracle（dynamic oracle）訓練、全域正規化。

</details>

## 延伸閱讀

- Jurafsky & Martin, *Speech and Language Processing* Ch. 19
- Kübler, McDonald & Nivre (2009). *Dependency Parsing*（Synthesis Lectures）
- Dozat & Manning (2017). *Deep Biaffine Attention for Neural Dependency Parsing*
- Universal Dependencies 官網：<https://universaldependencies.org/>
