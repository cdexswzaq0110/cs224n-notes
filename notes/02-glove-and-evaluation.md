# 02 GloVe、詞向量評估與詞義

> 對應講次：W25 Lecture 2「Word Vectors and Language Models」；W26 Lecture 2「Word Vectors」
> 核心論文：Pennington et al. 2014 *GloVe: Global Vectors for Word Representation*；Levy et al. 2015 *Improving Distributional Similarity with Lessons Learned from Word Embeddings*；Arora et al. 2018 *Linear Algebraic Structure of Word Senses*

## 學習目標

- 理解基於計數（count-based）的方法：共現矩陣、SVD、PPMI
- 理解 GloVe 如何結合「計數法」與「預測法」的優點，並推導其目標函數
- 掌握內在評估（intrinsic）與外在評估（extrinsic）
- 了解一詞多義（polysemy）在詞向量中的表現

---

## 1. 回顧：word2vec 的優化

word2vec 掃過語料中的每個視窗做 SGD。問題：
- 每個視窗只看到局部資訊，**沒有直接利用全域統計**
- 同一對詞 (c, o) 出現 1000 次就要更新 1000 次

那為什麼不先**數好**所有共現次數再一次處理？這就是計數法。

---

## 2. 基於計數的方法

### 2.1 共現矩陣（Co-occurrence Matrix）

設 $X_{ij}$ = 詞 $j$ 出現在詞 $i$ 的上下文視窗中的次數。例（視窗大小 1）：

語料：
- I like deep learning.
- I like NLP.
- I enjoy flying.

| | I | like | enjoy | deep | learning | NLP | flying | . |
|---|---|---|---|---|---|---|---|---|
| I | 0 | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
| like | 2 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| enjoy | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| learning | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| NLP | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 |
| flying | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| . | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 |

兩種選擇：
- **視窗式（window-based）**：捕捉語法與語意（類似 word2vec）
- **文件式（word-document matrix）**：捕捉主題，即 **LSA（Latent Semantic Analysis）** 的基礎

### 2.2 問題與 SVD 降維

原始共現向量：維度 $= |V|$、非常稀疏、對罕見詞不穩定。

**解法**：用**截斷 SVD** 降到 $k$ 維（通常 25–1000）：

$$
X \approx U_k \Sigma_k V_k^\top, \quad \text{詞向量} = U_k \Sigma_k \ (\text{或 } U_k)
$$

作業 A1 第一部分就是做這件事：建共現矩陣 → `TruncatedSVD` → 畫 2D 散佈圖。

### 2.3 計數法的改良技巧（Rohde et al. 2005, COALS）

- **處理高頻功能詞**：the、he、has 太常見會主導一切
  - 對計數取上限： $\min(X, t)$， $t \approx 100$
  - 取對數： $\log(1 + X)$
  - 直接忽略功能詞
- **加權視窗**：距離越近權重越大
- **用 Pearson 相關係數取代原始計數**，負值設為 0
- **PMI（Pointwise Mutual Information）**：

$$
\text{PMI}(w, c) = \log\frac{P(w, c)}{P(w)P(c)}, \qquad \text{PPMI}(w,c) = \max(\text{PMI}(w,c), 0)
$$

PMI 衡量「兩個詞一起出現的次數，比獨立情況下預期的多多少」。

> 📌 Levy & Goldberg (2014) 證明：**Skip-gram with Negative Sampling 隱含地在分解一個平移過的 PMI 矩陣**： $u_o^\top v_c \approx \text{PMI}(c, o) - \log K$。所以計數法與預測法其實非常相近！

### 2.4 計數法 vs. 預測法比較

| | 計數法（LSA, HAL, COALS, PPMI+SVD） | 預測法（word2vec, NNLM） |
|---|---|---|
| 訓練速度 | 快（一次 SVD） | 隨語料大小增長 |
| 統計效率 | 有效利用全域統計 | 統計使用較不充分 |
| 主要用途 | 捕捉詞相似度 | 在多數任務表現更好 |
| 缺點 | 高頻詞影響過大、SVD 計算量 $O(\lvert V\rvert^3)$ | 只看局部視窗 |
| 優點 | — | 能捕捉相似度以外的複雜模式（類比） |

---

## 3. GloVe：結合兩者

### 3.1 核心洞見：共現機率的**比值**編碼語意

| | $x$ = solid | $x$ = gas | $x$ = water | $x$ = fashion |
|---|---|---|---|---|
| $P(x \mid \text{ice})$ | 大 | 小 | 大 | 小 |
| $P(x \mid \text{steam})$ | 小 | 大 | 大 | 小 |
| $\dfrac{P(x\mid\text{ice})}{P(x\mid\text{steam})}$ | **大**（≫1） | **小**（≪1） | ≈1 | ≈1 |

實際數值（論文 Table 1，60 億詞語料）：solid 的比值約 8.9、gas 約 0.085、water 約 1.36、fashion 約 0.96。

**比值能區分「相關的詞」（solid vs gas 區分 ice 與 steam）與「無關/都相關的詞」（water、fashion → 比值 ≈ 1）。** 我們希望詞向量空間中的**線性差異**能捕捉這個比值。

### 3.2 推導 GloVe 目標函數

希望找到函數 $F$ 使

$$
F\big((w_i - w_j)^\top \tilde{w}_k\big) = \frac{P_{ik}}{P_{jk}}
$$

選 $F = \exp$，得到 $w_i^\top \tilde{w}_ k = \log P_{ik} = \log X_{ik} - \log X_i$。把 $\log X_i$ 吸收進偏差項 $b_i$，再為了對稱加上 $\tilde{b}_ k$：

$$
w_i^\top \tilde{w}_k + b_i + \tilde{b}_k = \log X_{ik}
$$

這就是「**內積 ≈ 共現次數的對數**」——也是 **log-bilinear 模型**。用加權最小平方法擬合：

$$
\boxed{J = \sum_{i,j=1}^{|V|} f(X_{ij})\left(w_i^\top \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij}\right)^2}
$$

### 3.3 加權函數 $f$

$$
f(x) = \begin{cases} (x / x_{\max})^{\alpha} & x \lt  x_{\max} \cr 1 & \text{otherwise}\end{cases}, \quad x_{\max} = 100,\  \alpha = 3/4
$$

設計原則：
1. $f(0) = 0$：不出現的配對不計（避免 $\log 0$），因此只需在**非零元素**上訓練 → 快
2. 非遞減：罕見共現權重較低（較雜訊）
3. 有上限：極高頻配對（"of the"）不會主導損失

又見到 3/4 次方了！和 word2vec 負採樣如出一轍。

### 3.4 GloVe 的優點

- 訓練快（只看非零共現，一次遍歷）
- 可擴展到大語料
- 小語料、小向量下表現也好
- 最終詞向量取 $w + \tilde{w}$（兩組向量相加，因對稱性而效果略好）

---

## 4. 如何評估詞向量

### 4.1 內在評估（Intrinsic Evaluation）

在**特定的子任務**上直接評估。
- ✅ 快、能幫助理解系統
- ❌ 不一定與真實任務表現相關

#### (a) 詞類比（Word Analogy）

$a : b :: c : ?$，求

$$
d = \arg\max_i \frac{(x_b - x_a + x_c)^\top x_i}{\Vert x_b - x_a + x_c\Vert}
$$

（需排除 $a, b, c$ 本身）。資料集：Google analogy（語意 + 語法類比）、BATS。

GloVe 論文的經典發現：
- 維度約 300 後效果趨於飽和
- 視窗大小約 8 對語意類比最好
- **語料越大越好**，且 Wikipedia 比新聞語料好（百科知識較豐富）

#### (b) 詞相似度（Word Similarity）

與人類評分比較相關性（Spearman's $\rho$）。資料集：WordSim-353、SimLex-999、MEN、RW（Rare Words）。

例：tiger–cat 7.35、book–paper 7.46、computer–internet 7.58、plane–car 5.77、stock–phone 1.62。

### 4.2 外在評估（Extrinsic Evaluation）

在**真實下游任務**上評估，例如命名實體辨識（NER）、情感分析。
- ✅ 最終真正在意的指標
- ❌ 慢；若表現不好，難以判斷是詞向量的問題還是其他元件的問題

GloVe 在 NER 上明顯優於 SVD 與 CBOW。

### 4.3 超參數的影響（Levy et al. 2015）

「Lessons Learned」這篇論文的重要結論：**許多方法間的差異其實來自超參數與技巧，而不是演算法本身**。把 word2vec 的技巧（負採樣的平滑、動態視窗、次取樣）移植到 PPMI+SVD，表現就差不多了。

---

## 5. 一詞多義（Word Senses）

"pike" 可以是：一種魚、長矛、收費公路、跳水姿勢……但只有一個向量，怎麼辦？

### 5.1 方法一：多原型（Multi-prototype）

Huang et al. (2012)：對每個詞的上下文做聚類，每個聚類學一個向量（bank₁、bank₂、…）。
缺點：意義的切分常常模糊、主觀。

### 5.2 方法二：線性疊加（Arora et al. 2018）

**一個詞的向量是其各義項向量的加權和（線性疊加）**：

$$
v_{\text{pike}} = \alpha_1 v_{\text{pike}_1} + \alpha_2 v_{\text{pike}_2} + \alpha_3 v_{\text{pike}_3}, \quad \alpha_i = \frac{f_i}{f_1 + f_2 + f_3}
$$

$f_i$ 是各義項的頻率。神奇之處：由於高維空間的**稀疏編碼**（sparse coding）理論，可以把各義項從疊加中分離出來！

### 5.3 現代解法：上下文詞向量

ELMo、BERT 等模型讓同一個詞在不同句子中有**不同的向量**（contextual embeddings），從根本解決多義問題。見第 08 章。

---

## 6. 從詞向量到分類：命名實體辨識（NER）

詞向量最常見的用途是作為下游模型的輸入。以 NER 為例：

```
句子：  Paris  Hilton  wished  to  stay  in  Paris  .
標籤：  PER    PER     O       O   O     O   LOC    O
```

**視窗分類（window classification）**：把中心詞與左右各 $m$ 個詞的向量串接，

$$
x_{\text{window}} = [x_{t-2}; x_{t-1}; x_t; x_{t+1}; x_{t+2}] \in \mathbb{R}^{5d}
$$

再送進 softmax 分類器或神經網路。這是第 03 章的起點。

### 6.1 要不要微調詞向量？

- 訓練資料**小** → 凍結預訓練詞向量（避免只更新訓練集中出現的詞，導致與未出現的近義詞「分離」）
- 訓練資料**大** → 微調（fine-tune）通常有幫助

---

## 7. 程式實作：PPMI + SVD 詞向量

```python
import numpy as np
from collections import Counter

def build_cooccurrence(corpus, window=2):
    vocab = sorted({w for sent in corpus for w in sent})
    w2i = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(vocab), len(vocab)))
    for sent in corpus:
        for t, w in enumerate(sent):
            for j in range(max(0, t - window), min(len(sent), t + window + 1)):
                if j != t:
                    X[w2i[w], w2i[sent[j]]] += 1
    return X, vocab

def ppmi(X, eps=1e-12):
    total = X.sum()
    p_wc = X / total
    p_w = X.sum(1, keepdims=True) / total
    p_c = X.sum(0, keepdims=True) / total
    pmi = np.log((p_wc + eps) / (p_w @ p_c + eps))
    return np.maximum(pmi, 0)

def svd_embeddings(M, k=50):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return U[:, :k] * S[:k]          # 每列是一個詞的 k 維向量

corpus = [["<START>", "all", "that", "glitters", "is", "not", "gold", "<END>"],
          ["<START>", "all", "is", "well", "that", "ends", "well", "<END>"]]
X, vocab = build_cooccurrence(corpus, window=1)
E = svd_embeddings(ppmi(X), k=2)
E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)   # 正規化後內積即餘弦
```

> 作業 A1 用的是 `<START>`/`<END>` 標記與 `sklearn.decomposition.TruncatedSVD`。大語料時請用稀疏矩陣（`scipy.sparse`），不要建稠密的 $|V|\times|V|$ 矩陣。

---

## 重點整理

- 計數法：共現矩陣 + SVD（LSA）、PPMI；快但受高頻詞影響
- 預測法：word2vec；能學複雜模式但只看局部視窗
- SGNS ≈ 分解平移的 PMI 矩陣——兩種方法本質相近
- **GloVe**：共現機率**比值**編碼語意 → 目標 $w_i^\top\tilde{w}_ j + b_i + \tilde{b}_ j \approx \log X_{ij}$，加權最小平方
- 加權函數 $f(x) = \min(1, (x/x_{\max})^{3/4})$
- 評估：內在（類比、相似度）vs 外在（NER 等真實任務）
- 一詞多義：詞向量是各義項的線性疊加；根本解法是上下文詞向量

## 自我檢測

1. 為什麼 GloVe 用「機率比值」而不是「機率本身」作為設計出發點？
2. GloVe 的加權函數 $f$ 為何要滿足 $f(0)=0$？
3. 內在評估與外在評估各有什麼優缺點？
4. 一個詞向量若是三個義項的加權和，為什麼還能從中分離出各義項？
5. 在只有 1,000 筆標註資料的情感分類任務上，你會微調 GloVe 詞向量嗎？為什麼？

<details>
<summary>參考答案</summary>

1. 單一機率同時受到「相關性」與「詞頻」影響；比值能消掉與兩者都相關或都無關的詞，凸顯真正有區分性的語意維度（如 solid vs gas）。
2. 避免 $\log 0$ 無定義，也讓我們只需在非零元素上計算，大幅加速。
3. 內在：快、可解釋，但不保證下游表現；外在：直接反映實際效果，但慢、難以歸因。
4. 高維空間中詞義向量是稀疏的，依稀疏編碼理論，只要義項數遠小於維度，疊加後仍可透過字典學習近似還原。
5. 通常不會（或只用很小的學習率）：資料少時微調只會移動訓練集中出現的詞，使它們與未出現的同義詞在空間中分離，反而降低泛化。

</details>

## 延伸閱讀

- Pennington, Socher & Manning (2014). *GloVe*
- Levy, Goldberg & Dagan (2015). *Improving Distributional Similarity with Lessons Learned from Word Embeddings*
- Arora et al. (2018). *Linear Algebraic Structure of Word Senses, with Applications to Polysemy*
- Yin & Shen (2018). *On the Dimensionality of Word Embedding*
