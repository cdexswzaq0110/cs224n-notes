# 01 NLP 簡史與詞向量（word2vec）

> 對應講次：W25 Lecture 1「Word Vectors」；W26 Lecture 1「History of NLP」、Lecture 2「Word Vectors」
> 核心論文：Mikolov et al. 2013a *Efficient Estimation of Word Representations in Vector Space*；Mikolov et al. 2013b *Distributed Representations of Words and Phrases and their Compositionality*

## 學習目標

- 了解 NLP 從規則式、統計式到神經網路與 LLM 的演進脈絡
- 理解「如何表示一個詞的意義」這個根本問題，以及 one-hot / WordNet 的缺點
- 掌握分布假說（distributional hypothesis）
- **完整推導** word2vec Skip-gram 的目標函數與梯度（作業 A2 必考）
- 理解負採樣（negative sampling）為何能大幅加速訓練

---

## 1. NLP 簡史（W26 Lecture 1）

| 時期 | 典型方法 | 代表成果 |
|---|---|---|
| 1950s–1980s 規則時代 | 人工撰寫文法規則、符號系統 | Georgetown–IBM 機器翻譯實驗（1954）、ELIZA（1966）、SHRDLU |
| 1990s–2000s 統計時代 | n-gram、HMM、CRF、統計機器翻譯（IBM Models、phrase-based MT） | 大量語料 + 機率模型取代規則 |
| 2010–2017 神經網路時代 | 詞向量、RNN/LSTM、Seq2Seq、Attention | word2vec（2013）、GloVe（2014）、Neural MT（2014–2016） |
| 2018–2020 預訓練時代 | 大規模預訓練 + 微調 | ELMo、GPT、BERT、T5 |
| 2020– LLM 時代 | 規模化、指令微調、RLHF、推理模型 | GPT-3（2020）、ChatGPT（2022）、開源 LLaMA 系列、推理模型（2024–） |

**關鍵轉折**：
1. 從「人寫規則」到「從資料學」
2. 從「為每個任務設計特徵」到「端到端學表示（representation learning）」
3. 從「每個任務訓練一個模型」到「一個預訓練模型 + 提示/微調解決所有任務」

---

## 2. 如何表示詞的意義？

### 2.1 WordNet：人工建構的詞彙網路

WordNet 是一個包含同義詞集合（synset）與上下位關係（hypernym，如「狗 is-a 動物」）的詞典。

**缺點**：
- 缺少細微語意差異（"proficient" 與 "good" 只在某些語境同義）
- 無法跟上新詞（"ghosting"、"yeet"）
- 主觀、需大量人力維護
- **無法計算精確的詞相似度**

### 2.2 One-hot 向量：離散符號表示

把每個詞看成一個獨立符號，詞彙量 $|V|$ 時：

$$
\text{motel} = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], \quad \text{hotel} = [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
$$

**致命問題**：任兩個不同詞的 one-hot 向量**正交**， $\text{motel}^\top \text{hotel} = 0$，所以完全沒有「相似度」的概念。而且維度 $|V|$ 可達數十萬到上百萬。

### 2.3 分布語意（Distributional Semantics）

> 「你可以從一個詞的鄰居認識它。」——J. R. Firth（1957）

**分布假說**：一個詞的意義由經常出現在其附近的詞（上下文，context）決定。

例：「…政府的**銀行**監管政策…」、「…央行宣布**銀行**準備率…」——「銀行」常與「政府」、「準備率」、「利率」同時出現。

因此我們為每個詞學一個**稠密向量（dense vector）**，通常 50–1000 維，讓出現在相似上下文的詞有相似向量。這就是**詞向量（word vectors / word embeddings）**。

---

## 3. word2vec 概觀

word2vec（Mikolov et al. 2013）的核心想法：

1. 準備一大堆文字（語料庫）
2. 詞彙表中每個詞用一個向量表示（隨機初始化）
3. 掃過文本的每個位置 $t$，有一個**中心詞（center word）** $c$ 與周圍的**上下文詞（outside / context words）** $o$
4. 用 $c$ 與 $o$ 的詞向量相似度計算「給定 $c$ 時出現 $o$ 的機率」
5. **調整詞向量使這個機率最大化**

兩種架構：
- **Skip-gram（SG）**：用中心詞預測上下文詞（本章重點）
- **CBOW（Continuous Bag of Words）**：用上下文詞（取平均）預測中心詞

```
視窗大小 m = 2，中心詞 = "banking"

... problems  turning   into   [banking]   crises   as ...
              ↑ w_{t-2}  ↑ w_{t-1}  ↑ w_t   ↑ w_{t+1}  ↑ w_{t+2}
              P(w_{t-2}|w_t) ... 對每個上下文詞都計算條件機率
```

---

## 4. Skip-gram 目標函數

### 4.1 概似函數

對每個位置 $t = 1, \dots, T$，在大小為 $m$ 的視窗內預測上下文詞：

$$
L(\theta) = \prod_{t=1}^{T} \prod_{\substack{-m \le j \le m \cr j \ne 0}} P(w_{t+j} \mid w_t; \theta)
$$

### 4.2 目標函數（平均負對數概似）

$$
J(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \sum_{\substack{-m \le j \le m \cr j \ne 0}} \log P(w_{t+j} \mid w_t; \theta)
$$

**最小化 $J$ ⇔ 最大化預測準確度。**

### 4.3 如何計算 $P(o \mid c)$

每個詞 $w$ 有**兩個**向量：
- $v_w$：當 $w$ 是**中心詞**時使用
- $u_w$：當 $w$ 是**上下文詞**時使用

$$
\boxed{P(o \mid c) = \frac{\exp(u_o^\top v_c)}{\sum_{w \in V} \exp(u_w^\top v_c)}}
$$

這就是對所有詞的內積分數做 softmax：
- 分子：內積越大 → 越相似 → 機率越高
- 分母：對整個詞彙表正規化

參數 $\theta$ 為所有向量，共 $2|V|d$ 個參數。

> 💡 **為什麼要兩個向量？** 數學上比較好優化（一個詞與自己的內積 $v_w^\top v_w$ 會在同一式子出現，梯度較複雜）；而且一個詞很少出現在自己的視窗內。訓練完通常取 $(u_w + v_w)/2$ 或只用 $v_w$ 作為最終詞向量。

---

## 5. 梯度推導（作業 A2 核心）

把單一 (c, o) 對的損失記為

$$
J_{\text{naive-softmax}}(v_c, o, U) = -\log P(o \mid c) = -u_o^\top v_c + \log \sum_{w \in V}\exp(u_w^\top v_c)
$$

令 $U = [u_1, u_2, \dots, u_{|V|}] \in \mathbb{R}^{d \times |V|}$（每行是一個上下文向量）， $\hat{y} = \text{softmax}(U^\top v_c) \in \mathbb{R}^{|V|}$， $y$ 為正確詞 $o$ 的 one-hot。

### 5.1 對中心詞向量 $v_c$ 的梯度

$$
\begin{aligned}
\frac{\partial J}{\partial v_c}
&= -u_o + \frac{1}{\sum_{w}\exp(u_w^\top v_c)} \sum_{x \in V} \exp(u_x^\top v_c)\thinspace u_x \cr
&= -u_o + \sum_{x \in V} \underbrace{\frac{\exp(u_x^\top v_c)}{\sum_w \exp(u_w^\top v_c)}}_{P(x \mid c)}\thinspace u_x \cr
&= -u_o + \sum_{x \in V} P(x \mid c)\thinspace u_x
\end{aligned}
$$

**直覺**：梯度 = 「模型期望的上下文向量」−「實際觀察到的上下文向量」。

向量化寫法：

$$
\boxed{\frac{\partial J}{\partial v_c} = U(\hat{y} - y)}
$$

### 5.2 對上下文詞向量 $u_w$ 的梯度

- 若 $w = o$（正確答案）： $\dfrac{\partial J}{\partial u_o} = -v_c + P(o \mid c)\thinspace v_c = (\hat{y}_o - 1)\thinspace v_c$
- 若 $w \ne o$： $\dfrac{\partial J}{\partial u_w} = P(w \mid c)\thinspace v_c = \hat{y}_w\thinspace v_c$

合併成矩陣形式：

$$
\boxed{\frac{\partial J}{\partial U} = v_c (\hat{y} - y)^\top} \in \mathbb{R}^{d\times |V|}
$$

> 這兩個式子都是 §00 中「softmax + 交叉熵梯度 = $\hat{y} - y$」再套鏈鎖律的結果：分數 $s = U^\top v_c$， $\partial J / \partial s = \hat y - y$，所以 $\partial J/\partial v_c = U (\hat y - y)$、 $\partial J/\partial U = v_c (\hat y - y)^\top$。

### 5.3 問題：分母太貴

每算一次 $P(o\mid c)$ 都要對整個詞彙表（ $|V| \approx 10^5$– $10^6$）求和，梯度 $\partial J/\partial U$ 也會更新**所有**上下文向量。太慢了！

---

## 6. 負採樣（Negative Sampling）

### 6.1 想法

把「從 $|V|$ 個詞中選出正確的那一個」（多分類）改成「判斷 (c, o) 是不是真的共同出現」（二元分類）：

- **正樣本**：真實的 (中心詞, 上下文詞) 對
- **負樣本**：中心詞配上 $K$ 個**隨機抽樣**的詞（通常 $K = 5\sim 20$）

### 6.2 目標函數

$$
\boxed{J_{\text{neg-sample}}(v_c, o, U) = -\log \sigma(u_o^\top v_c) - \sum_{k=1}^{K} \log \sigma(-u_{k}^\top v_c)}
$$

其中 $\sigma(x) = \frac{1}{1+e^{-x}}$，並利用 $1 - \sigma(x) = \sigma(-x)$。
- 第一項：讓真實上下文詞的機率高（內積大）
- 第二項：讓隨機詞的機率低（內積小）

### 6.3 梯度

利用 $\frac{d}{dx}\log\sigma(x) = 1 - \sigma(x)$：

$$
\begin{aligned}
\frac{\partial J}{\partial v_c} &= -(1 - \sigma(u_o^\top v_c))\thinspace u_o + \sum_{k=1}^{K} (1 - \sigma(-u_k^\top v_c))\thinspace u_k \cr
\frac{\partial J}{\partial u_o} &= -(1 - \sigma(u_o^\top v_c))\thinspace v_c \cr
\frac{\partial J}{\partial u_k} &= (1 - \sigma(-u_k^\top v_c))\thinspace v_c, \quad k = 1,\dots,K
\end{aligned}
$$

> ⚠️ **作業陷阱**：若同一個負樣本詞被抽到多次， $\partial J/\partial u_k$ 要**累加**（不能覆蓋）。

**加速效果**：每次只更新 $K+1$ 個上下文向量，計算量從 $O(|V|d)$ 降到 $O(Kd)$。

### 6.4 負樣本怎麼抽？

使用 **unigram 分布的 3/4 次方**：

$$
P_n(w) = \frac{U(w)^{3/4}}{Z}
$$

$U(w)$ 是詞頻。3/4 次方讓**罕見詞被抽到的機率提高**、常見詞降低。例：

| 詞 | 原始頻率 | ^0.75 後（未正規化） |
|---|---|---|
| is | 0.9 | 0.92 |
| Constitution | 0.09 | 0.16 |
| bombastic | 0.01 | 0.032 |

"bombastic" 的相對機率提升了約 3 倍。

### 6.5 其他技巧

- **高頻詞次取樣（subsampling）**：以機率 $1 - \sqrt{t/f(w)}$ 丟棄高頻詞（如 "the"、"的"）， $t \approx 10^{-5}$。加速且提升罕見詞品質。
- **動態視窗**：實際視窗大小在 $[1, m]$ 隨機取，等於讓近的詞權重較大。

---

## 7. 訓練：SGD

整個語料庫的梯度太貴，所以用 **SGD**：每次取一個視窗（或一小批視窗）計算梯度並更新。

> 💡 **稀疏更新**：每個視窗只有 $2m+1$ 個詞出現，所以 $\nabla_\theta J$ 非常稀疏。實作上只更新出現的那幾列（PyTorch 的 `nn.Embedding(sparse=True)`），或使用 hash 表儲存詞向量。

---

## 8. 程式實作

### 8.1 NumPy 版 naive softmax 與 negative sampling

完整可執行版本與梯度檢查見 [`code/word2vec_numpy.py`](../code/word2vec_numpy.py)。核心如下：

```python
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()

def naive_softmax_loss_and_gradient(v_c, o, U):
    """
    v_c: (d,)        中心詞向量
    o:   int         正確上下文詞的索引
    U:   (|V|, d)    所有上下文詞向量（注意：每一「列」是一個詞，與推導中的轉置）
    """
    y_hat = softmax(U @ v_c)                 # (|V|,)
    loss = -np.log(y_hat[o])
    delta = y_hat.copy()
    delta[o] -= 1.0                          # ŷ - y
    grad_v_c = U.T @ delta                   # (d,)    = U(ŷ - y)
    grad_U = np.outer(delta, v_c)            # (|V|,d) = (ŷ - y) v_cᵀ
    return loss, grad_v_c, grad_U

def neg_sampling_loss_and_gradient(v_c, o, U, neg_ids):
    """neg_ids: 長度 K 的負樣本索引（可能重複）"""
    u_o = U[o]
    s_o = sigmoid(u_o @ v_c)
    s_k = sigmoid(-U[neg_ids] @ v_c)         # (K,)
    loss = -np.log(s_o) - np.log(s_k).sum()

    grad_v_c = -(1 - s_o) * u_o + ((1 - s_k)[:, None] * U[neg_ids]).sum(0)
    grad_U = np.zeros_like(U)
    grad_U[o] += -(1 - s_o) * v_c
    np.add.at(grad_U, neg_ids, (1 - s_k)[:, None] * v_c)  # 重複索引要累加！
    return loss, grad_v_c, grad_U
```

> `np.add.at` 是「無緩衝」的加法，遇到重複索引會正確累加；若寫成 `grad_U[neg_ids] += ...` 重複的索引只會加一次，是作業最常見的 bug。

### 8.2 PyTorch 版 Skip-gram with Negative Sampling

```python
import torch, torch.nn as nn, torch.nn.functional as F

class SGNS(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()
        self.center = nn.Embedding(vocab_size, dim)    # v
        self.context = nn.Embedding(vocab_size, dim)   # u
        nn.init.uniform_(self.center.weight, -0.5/dim, 0.5/dim)
        nn.init.zeros_(self.context.weight)

    def forward(self, c, o, neg):          # c: (B,), o: (B,), neg: (B, K)
        v_c = self.center(c)               # (B, d)
        u_o = self.context(o)              # (B, d)
        u_k = self.context(neg)            # (B, K, d)
        pos = F.logsigmoid((u_o * v_c).sum(-1))                         # (B,)
        negs = F.logsigmoid(-(u_k @ v_c.unsqueeze(-1)).squeeze(-1))     # (B, K)
        return -(pos + negs.sum(-1)).mean()
```

### 8.3 用 gensim 快速訓練

```python
from gensim.models import Word2Vec
sentences = [["我", "喜歡", "自然", "語言", "處理"], ...]   # 中文需先斷詞（如 jieba / CKIP）
model = Word2Vec(sentences, vector_size=100, window=5, min_count=5,
                 sg=1, negative=10, workers=4, epochs=5)
model.wv.most_similar("語言", topn=10)
```

---

## 9. 詞向量的有趣性質

訓練好的詞向量會呈現**線性語意結構**：

$$
v_{\text{king}} - v_{\text{man}} + v_{\text{woman}} \approx v_{\text{queen}}
$$

這稱為**詞類比（word analogy）**。其他例子：
- 國家–首都： $v_{\text{Paris}} - v_{\text{France}} + v_{\text{Italy}} \approx v_{\text{Rome}}$
- 時態： $v_{\text{walking}} - v_{\text{walked}} + v_{\text{swam}} \approx v_{\text{swimming}}$

**為什麼會這樣？** 第 02 章會用共現機率的比值解釋（GloVe 的動機）。

⚠️ **偏見問題**：詞向量也會學到語料中的社會偏見，例如 $v_{\text{man}} : v_{\text{programmer}} :: v_{\text{woman}} : v_{\text{homemaker}}$（Bolukbasi et al. 2016）。作業 A1 會讓你親自觀察這點。

---

## 重點整理

- 分布假說：詞的意義由其上下文決定 → 用稠密向量表示詞
- Skip-gram：用中心詞 $c$ 預測上下文 $o$， $P(o\mid c) = \text{softmax}(u_o^\top v_c)$
- 每個詞兩組向量： $v$（中心）、 $u$（上下文）
- **梯度**： $\partial J/\partial v_c = U(\hat{y}-y)$； $\partial J / \partial U = v_c(\hat{y}-y)^\top$
- Naive softmax 的分母要跑整個詞彙表，太慢 → **負採樣**改成二元分類，只看 $K$ 個負樣本
- 負樣本從 $U(w)^{3/4}$ 分布抽取；高頻詞做次取樣
- 詞向量具有線性類比結構，也會繼承社會偏見

## 自我檢測

1. 為什麼 one-hot 向量無法表示詞相似度？
2. 推導 $\partial J_{\text{naive-softmax}}/\partial v_c$，並解釋其直覺意義。
3. 什麼情況下 $\partial J/\partial v_c = 0$？
4. 負採樣的損失中，為什麼對負樣本用 $\sigma(-u_k^\top v_c)$？
5. 若視窗大小 $m=2$、語料有 $T$ 個詞，一個 epoch 會產生多少個 (c, o) 訓練對？
6. 為什麼負採樣要用 $3/4$ 次方而不是原始的詞頻？

<details>
<summary>參考答案</summary>

1. 任兩個不同詞的 one-hot 向量內積為 0、歐氏距離皆為 $\sqrt 2$，所有詞彼此「一樣遠」。
2. 見 §5.1。直覺：把 $v_c$ 往「真實上下文 $u_o$」推、往「模型目前預期的平均上下文 $\sum_x P(x|c)u_x$」的反方向拉。
3. 當 $\sum_x P(x\mid c)\thinspace u_x = u_o$，即模型預期的上下文向量等於觀察到的上下文向量（例如模型以機率 1 預測 $o$）。
4. 我們希望負樣本「不是」真實上下文的機率高， $P(\text{not real}) = 1 - \sigma(u_k^\top v_c) = \sigma(-u_k^\top v_c)$。
5. 約 $2mT = 4T$ 個（忽略句子邊界）。
6. 原始頻率下常見詞（the、a）幾乎佔滿負樣本，模型學不到罕見詞的區分；3/4 次方把分布壓平，讓罕見詞有更多機會被當作負樣本，實驗上效果最好。

</details>

## 延伸閱讀

- Mikolov et al. (2013a, 2013b) — word2vec 原始論文
- Goldberg & Levy (2014). *word2vec Explained: Deriving Mikolov et al.'s Negative-Sampling Word-Embedding Method*
- Levy & Goldberg (2014). *Neural Word Embedding as Implicit Matrix Factorization* — 證明 SGNS 等價於分解平移後的 PMI 矩陣
- Rong (2014). *word2vec Parameter Learning Explained* — 非常詳細的梯度推導
