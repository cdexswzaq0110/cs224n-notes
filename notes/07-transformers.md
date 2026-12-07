# 07 Transformer 完全解析 ⭐⭐⭐

> 對應講次：W25 Lecture 8「Transformers」；W26 Lecture 5「Transformers」
> 核心論文：Vaswani et al. (2017) *Attention Is All You Need*；Ba et al. (2016) *Layer Normalization*；Su et al. (2021) *RoFormer: Enhanced Transformer with Rotary Position Embedding*
> 推薦閱讀：Jay Alammar *The Illustrated Transformer*；Jurafsky & Martin Ch. 9
> 對應作業：W26 A3「Self-attention and Transformers」、Default Final Project（minGPT-2）

這是整門課**最重要的一章**。現代所有 LLM（GPT、LLaMA、Claude、Gemini……）都建立在 Transformer 之上。建議讀三遍，並親手實作一次。

## 學習目標

- 理解 RNN 的根本限制與 Transformer 的動機
- **從零推導** self-attention 的矩陣形式，理解 Q、K、V 的角色
- 理解 Transformer 的每個元件為何存在：位置編碼、FFN、masking、multi-head、縮放、殘差、LayerNorm
- 區分 Encoder-only / Decoder-only / Encoder-Decoder
- 理解計算複雜度與現代改良（RoPE、RMSNorm、SwiGLU、GQA、KV cache、FlashAttention）
- 能自己寫出一個 decoder-only Transformer

---

## 1. 動機：RNN 的兩大問題

### 1.1 線性互動距離（Linear interaction distance）

RNN 由左到右展開，兩個相距 $n$ 的詞需要 $O(n)$ 步才能互動。
- 長距離依存難以學習（梯度消失）
- 詞的線性順序被「硬編碼」進模型，但語言的句法結構並不是線性的

### 1.2 無法平行化

前向與反向都需要 $O(n)$ 個**不可平行**的步驟： $h^{(t)}$ 必須等 $h^{(t-1)}$ 算完。GPU 擅長大量平行運算，RNN 無法充分利用，**限制了能訓練的資料量與模型大小**。

### 1.3 注意力怎麼樣？

注意力把每個詞的表示當作 query，去存取並整合一組 values 的資訊：
- **不可平行的運算數不隨序列長度增加**
- **最大互動距離 $O(1)$**：所有詞在每一層都能直接互動

👉 **只用注意力（self-attention）建構模型，不要循環！**

---

## 2. Self-Attention

### 2.1 鍵值查詢的直覺

注意力像是一個**模糊的鍵值查詢表（soft lookup table）**：
- 一般的 Python dict：query 精確匹配某個 key，回傳對應的 value
- 注意力：query 與**所有** key 計算相似度，用 softmax 權重對**所有** value 做加權平均

### 2.2 計算步驟

輸入序列 $w_{1:n}$，詞嵌入 $x_i = E w_i \in \mathbb{R}^d$。

**Step 1**：用三個權重矩陣 $Q, K, V \in \mathbb{R}^{d\times d}$ 把每個詞變成 query、key、value：

$$
q_i = Q x_i, \quad k_i = K x_i, \quad v_i = V x_i
$$

**Step 2**：計算 query 與 key 的兩兩相似度，並以 softmax 正規化：

$$
e_{ij} = q_i^\top k_j, \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{j'}\exp(e_{ij'})}
$$

**Step 3**：每個詞的輸出 = values 的加權和：

$$
o_i = \sum_{j} \alpha_{ij}\thinspace v_j
$$

### 2.3 矩陣形式（必須熟練！）

把整個序列疊成矩陣 $X = [x_1; \dots; x_n] \in \mathbb{R}^{n\times d}$（**每一列是一個詞**）：

$$
XQ \in \mathbb{R}^{n\times d}, \quad XK \in \mathbb{R}^{n \times d}, \quad XV \in \mathbb{R}^{n\times d}
$$

所有 query-key 內積一次算完：

$$
XQ\thinspace(XK)^\top = XQK^\top X^\top \in \mathbb{R}^{n\times n}
$$

$$
\boxed{\text{output} = \text{softmax}\left(XQ\thinspace(XK)^\top\right) XV \in \mathbb{R}^{n \times d}}
$$

softmax 沿著**最後一維**（每一列）做。

```
     XQ          (XK)ᵀ                    softmax(·)        XV           output
  ┌───────┐   ┌─────────┐              ┌─────────┐    ┌───────┐    ┌───────┐
  │ n × d │ × │  d × n  │ = scores →   │  n × n  │ ×  │ n × d │ =  │ n × d │
  └───────┘   └─────────┘              └─────────┘    └───────┘    └───────┘
                                       第 i 列 = 詞 i 對所有詞的注意力權重
```

### 2.4 為什麼要分開 Q、K、V？

如果直接用 $x_i^\top x_j$ 當分數，相似度是對稱的，且「我想找什麼（query）」與「我能提供什麼（key）」和「我實際傳遞什麼（value）」被綁在一起。分開後：
- $Q, K$ 讓模型學習**非對稱**、**任務相關**的相似度： $q_i^\top k_j = x_i^\top Q^\top K x_j$，相當於學一個雙線性形式 $Q^\top K$（低秩時就是第 06 章的降秩乘法注意力）
- $V$ 讓模型決定要傳遞什麼資訊

---

## 3. 讓 Self-Attention 成為可用的建構區塊

光有 self-attention 還不夠，有三個問題：

| 問題 | 解法 |
|---|---|
| 1. 沒有順序概念（集合運算，排列不變） | **位置編碼（position representation）** |
| 2. 沒有非線性（只是 values 的加權平均） | 每個位置加一個**前饋網路（FFN）** |
| 3. 語言模型不能看到未來 | **遮罩（masking）**：把未來位置的分數設為 $-\infty$ |

### 3.1 問題一：位置編碼

Self-attention 對輸入的排列是**等變**（permutation equivariant）的：打亂詞序，輸出只是跟著打亂，每個詞的表示不變。「狗咬人」和「人咬狗」對它來說是一樣的！

#### (a) 正弦位置編碼（Sinusoidal，原始 Transformer）

$$
p_i \in \mathbb{R}^d, \qquad
p_i^{(2j)} = \sin\left(\frac{i}{10000^{2j/d}}\right), \quad p_i^{(2j+1)} = \cos\left(\frac{i}{10000^{2j/d}}\right)
$$

把 $\tilde{x}_i = x_i + p_i$ 作為輸入。

- ✅ 週期性暗示「絕對位置不那麼重要」；不同頻率的組合讓每個位置有獨特編碼
- ✅ $p_{i+k}$ 可以表示為 $p_i$ 的線性函數（旋轉），理論上便於學習相對位置
- ❌ 不可學習；外推到更長序列的效果實際上並不好

#### (b) 可學習的絕對位置編碼（Learned absolute）

$P \in \mathbb{R}^{d \times n}$ 全部作為參數學習（BERT、GPT-2 使用）。
- ✅ 彈性大，每個位置自己學
- ❌ **無法外推**到超過訓練長度 $n$ 的位置

#### (c) 相對位置編碼（Relative，Shaw et al. 2018；T5 bias；ALiBi）

在注意力分數中加入只依賴 $i - j$ 的項，例如 ALiBi： $e_{ij} = q_i^\top k_j - m\cdot|i-j|$。

#### (d) 旋轉位置編碼 RoPE（Su et al. 2021）⭐ 現代 LLM 標配

**目標**：希望 $q_i^\top k_j$ 只依賴內容與**相對位置 $i - j$**。

**做法**：把 query/key 的每兩個維度視為一個 2D 平面上的向量，依位置 $i$ 旋轉角度 $i\theta$：

$$
R_{\theta, i} = \begin{pmatrix}\cos i\theta & -\sin i\theta \cr \sin i\theta & \cos i\theta\end{pmatrix}, \qquad
\tilde{q}_i = R_{\theta,i}\thinspace q_i, \quad \tilde{k}_j = R_{\theta,j}\thinspace k_j
$$

由於旋轉矩陣滿足 $R_{\theta,i}^\top R_{\theta,j} = R_{\theta, j-i}$：

$$
\tilde{q}_i^\top \tilde{k}_j = q_i^\top R_{\theta,i}^\top R_{\theta,j}\thinspace k_j = q_i^\top R_{\theta,j-i}\thinspace k_j
$$

**只依賴相對位置 $j - i$！** 對 $d$ 維向量，把它切成 $d/2$ 組，每組用不同頻率 $\theta_m = 10000^{-2m/d}$。

```python
def apply_rope(x, pos):            # x: (..., n, d)，d 為偶數
    d = x.shape[-1]
    theta = 10000 ** (-np.arange(0, d, 2) / d)          # (d/2,)
    ang = pos[:, None] * theta[None, :]                  # (n, d/2)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out
```

> RoPE 被 LLaMA、Qwen、Mistral 等幾乎所有開源 LLM 採用；長上下文擴展技術（Position Interpolation、NTK-aware scaling、YaRN）也都是修改 RoPE 的頻率。

### 3.2 問題二：加入非線性——前饋網路（FFN）

在每個位置**獨立地**套用同一個 MLP：

$$
m_i = \text{FFN}(o_i) = W_2\thinspace \text{ReLU}(W_1 o_i + b_1) + b_2
$$

- 通常隱藏層維度 $d_{\text{ff}} = 4d$
- 直覺：attention 負責「**在位置間搬運資訊**」，FFN 負責「**在每個位置上處理資訊**」
- 研究（Geva et al. 2021）指出 FFN 像是「鍵值記憶體」，儲存大量事實知識
- 現代變體：**SwiGLU**（LLaMA） $\text{FFN}(x) = W_2\left(\text{SiLU}(W_1 x) \odot W_3 x\right)$

### 3.3 問題三：遮罩——不偷看未來

語言模型（以及 decoder）預測第 $i$ 個詞時，只能看到 $1, \dots, i$（含自己作為已知輸入）的位置。

**天真做法**：每個時間步只用過去的 keys/values → 無法平行。

**聰明做法**：仍然一次算完整個 $n\times n$ 分數矩陣，再把未來位置設為 $-\infty$：

$$
e_{ij} = \begin{cases} q_i^\top k_j & j \le i \cr -\infty & j \gt  i\end{cases}
$$

softmax 後 $\exp(-\infty) = 0$，未來位置的權重為 0。這個下三角矩陣叫 **causal mask**。

```
       k1   k2   k3   k4
q1  [  ✓   -∞   -∞   -∞ ]
q2  [  ✓    ✓   -∞   -∞ ]
q3  [  ✓    ✓    ✓   -∞ ]
q4  [  ✓    ✓    ✓    ✓ ]
```

**訓練時一次平行計算所有位置的預測**，這是 Transformer 訓練比 RNN 快得多的關鍵。

### 3.4 小結：最小的 Self-Attention 建構區塊

```
輸入 → 詞嵌入 + 位置編碼 → [Masked Self-Attention → FFN] × L → 輸出機率
```

---

## 4. 完整的 Transformer

還需要幾個關鍵改良：

### 4.1 Multi-Head Attention

**問題**：單一注意力頭中，每個詞只能用一種方式「看」其他詞。但我們可能想同時關注不同面向（語法關係、指代、語意相關……）。

**做法**：用 $h$ 組 $Q_\ell, K_\ell, V_\ell \in \mathbb{R}^{d\times (d/h)}$，每組獨立做注意力：

$$
\text{output}_\ell = \text{softmax}\left(XQ_\ell K_\ell^\top X^\top\right) XV_\ell \in \mathbb{R}^{n\times d/h}
$$

再串接並經過輸出投影 $Y \in \mathbb{R}^{d \times d}$：

$$
\text{output} = [\text{output}_1; \dots; \text{output}_h]\thinspace Y
$$

**計算量與單頭相同！** 實作時：
1. 一次算出 $XQ \in \mathbb{R}^{n \times d}$
2. reshape 成 $\mathbb{R}^{n \times h \times d/h}$，再 transpose 成 $\mathbb{R}^{h\times n\times d/h}$
3. 對每個 head 做批次矩陣乘法

```python
B, n, d = x.shape
q = (x @ Wq).view(B, n, h, d // h).transpose(1, 2)   # (B, h, n, d/h)
k = (x @ Wk).view(B, n, h, d // h).transpose(1, 2)
v = (x @ Wv).view(B, n, h, d // h).transpose(1, 2)
att = (q @ k.transpose(-2, -1)) / math.sqrt(d // h)   # (B, h, n, n)
att = att.masked_fill(causal_mask[:n, :n] == 0, float('-inf'))
att = F.softmax(att, dim=-1)
y = (att @ v).transpose(1, 2).contiguous().view(B, n, d)  # 合併 heads
y = y @ Wo
```

### 4.2 Scaled Dot-Product Attention

$$
\boxed{\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V}
$$

**為什麼要除以 $\sqrt{d_k}$？**

假設 $q, k$ 的各分量獨立、平均 0、變異數 1，則

$$
\text{Var}(q^\top k) = \text{Var}\left(\sum_{i=1}^{d_k} q_i k_i\right) = \sum_{i=1}^{d_k}\text{Var}(q_ik_i) = d_k
$$

維度越大，內積的變異數越大 → softmax 輸入的數值很極端 → softmax 趨近 one-hot → **梯度極小**（飽和）。除以 $\sqrt{d_k}$ 讓變異數回到 1。

### 4.3 殘差連接（Residual Connections）

$$
X^{(i)} = X^{(i-1)} + \text{Layer}(X^{(i-1)})
$$

- 讓梯度可以直接流過（梯度 = 1 的捷徑），深層網路更好訓練
- 模型只需學習「對輸入的修正量（residual）」
- 損失地形更平滑（Li et al. 2018 視覺化研究）
- **殘差流（residual stream）觀點**：每一層都在讀取、寫入一條共享的資訊高速公路（可解釋性研究常用的框架，第 15 章）

### 4.4 Layer Normalization

**問題**：隱藏向量中有很多無資訊的數值變動，使訓練不穩。

**做法**：對**每個樣本、每個位置**的 $d$ 維向量做正規化：

$$
\mu = \frac{1}{d}\sum_{j=1}^{d}x_j, \qquad \sigma = \sqrt{\frac{1}{d}\sum_{j=1}^{d}(x_j - \mu)^2}
$$

$$
\text{LayerNorm}(x) = \frac{x - \mu}{\sigma + \epsilon}\odot\gamma + \beta
$$

$\gamma, \beta \in \mathbb{R}^d$ 是可學習的增益與偏差。

- **LayerNorm vs BatchNorm**：BatchNorm 跨 batch 正規化，對變長序列與小 batch 不友善；LayerNorm 只在單一向量內正規化，與 batch 無關
- **RMSNorm**（LLaMA 等使用）：省略減平均， $\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum x_j^2 + \epsilon}}\odot \gamma$，更快且效果相當

### 4.5 Pre-Norm vs Post-Norm

| | Post-Norm（原始論文） | Pre-Norm（GPT-2 之後的主流） |
|---|---|---|
| 公式 | $\text{LN}(x + \text{Sublayer}(x))$ | $x + \text{Sublayer}(\text{LN}(x))$ |
| 優點 | 調好時最終效果可能略好 | 殘差路徑上沒有 LN，梯度更穩定；**不需 warmup 也較易訓練** |
| 缺點 | 深層時需要 learning-rate warmup，不穩定 | 最後需要額外一個 LN |

### 4.6 Transformer Decoder Block（Decoder-only，如 GPT）

```
x ─┬──────────────────────────────┐
   └→ LayerNorm → Masked Multi-Head Self-Attention ─→ (+) ─┬─────────────────┐
                                                           └→ LayerNorm → FFN ─→ (+) → 輸出
```

疊 $L$ 層，最後 LayerNorm → 線性層（通常與詞嵌入矩陣共享權重，**weight tying**）→ softmax。

### 4.7 Transformer Encoder

和 decoder 一樣，但**沒有 causal mask**——每個詞都能看到整個序列（雙向）。BERT 就是 encoder-only。

### 4.8 Encoder-Decoder 與 Cross-Attention

翻譯等 seq2seq 任務：encoder 處理源句（雙向），decoder 生成目標句（causal）。Decoder 每個 block 多一個 **cross-attention** 子層：

- **Queries 來自 decoder**： $q_i = Q z_i$（ $z_i$ 為 decoder 的隱藏狀態）
- **Keys 與 values 來自 encoder 的最終輸出** $h_1, \dots, h_n$： $k_j = K h_j$， $v_j = V h_j$

$$
\text{output} = \text{softmax}\left(ZQ\thinspace(HK)^\top\right)HV
$$

這就是第 06 章 Seq2Seq 注意力的直接推廣。

```
Encoder block:  [Self-Attn (雙向)] → [FFN]
Decoder block:  [Masked Self-Attn] → [Cross-Attn (Q 來自 decoder, K/V 來自 encoder)] → [FFN]
（每個子層都有 residual + LayerNorm）
```

### 4.9 三種架構總覽

| 類型 | 注意力 | 預訓練目標 | 代表模型 | 擅長 |
|---|---|---|---|---|
| Encoder-only | 雙向 | Masked LM | BERT、RoBERTa、DeBERTa | 分類、抽取、句子表示 |
| Encoder-Decoder | 雙向 + causal + cross | Span corruption | T5、BART、原始 Transformer | 翻譯、摘要 |
| Decoder-only | causal | 下一個詞預測 | GPT 系列、LLaMA、Claude | 生成、通用 LLM |

---

## 5. Transformer 的成果與缺點

### 5.1 成果

- 機器翻譯：原論文在 WMT14 英德、英法達到 SOTA，訓練成本只有先前方法的一小部分
- 預訓練模型全面以 Transformer 為骨幹（第 08 章）
- 擴展到其他領域：視覺（ViT）、語音、蛋白質結構（AlphaFold）、強化學習

### 5.2 缺點：二次方的計算量

Self-attention 要計算所有 $n^2$ 對互動：

$$
\text{時間 } O(n^2 d), \qquad \text{記憶體 } O(n^2)\ (\text{分數矩陣})
$$

RNN 只需 $O(nd^2)$。 $n$ 很大（長文件、長影片）時成本很高。

**改良方向**：
- **線性/稀疏注意力**：Linformer（把序列長度投影到低維）、BigBird（局部 + 全域 + 隨機注意力）、Performer（核近似）——實務上很少在大模型中取代標準注意力
- **系統層面最佳化**：**FlashAttention**（Dao et al. 2022）——數學上與標準注意力完全相同，但透過分塊（tiling）與在線 softmax（online softmax），避免把 $n\times n$ 矩陣寫入 GPU HBM，大幅減少記憶體存取。**這是現今的標配**
- **State Space Models / Mamba**：線性時間的替代架構

### 5.3 推論加速：KV Cache

自迴歸生成時，第 $t$ 步只需要新 token 的 query；過去 token 的 keys 與 values 不會改變，可以**快取**：

```python
# 生成第 t 個 token 時
k_new, v_new = x_t @ Wk, x_t @ Wv
K_cache = concat(K_cache, k_new); V_cache = concat(V_cache, v_new)
out_t = softmax(q_t @ K_cache.T / sqrt(d)) @ V_cache     # 只算一列！
```

每步計算從 $O(t^2 d)$ 降到 $O(td)$，代價是 KV cache 的記憶體： $2 \times L \times n \times d \times$ batch。

**減少 KV cache 的架構**：
- **Multi-Query Attention（MQA）**：所有 head 共用一組 K、V
- **Grouped-Query Attention（GQA）**：每 $g$ 個 query head 共用一組 K、V（LLaMA 2/3 使用）
- **Multi-head Latent Attention（MLA）**：DeepSeek-V2/V3 把 K、V 壓縮成低維潛在向量

---

## 6. 參數量與計算量估算（面試常考）

以 decoder-only Transformer 為例，模型維度 $d$、層數 $L$、詞彙表 $|V|$、 $d_{\text{ff}} = 4d$：

| 元件 | 參數量 |
|---|---|
| 每層 attention（ $W_Q, W_K, W_V, W_O$） | $4d^2$ |
| 每層 FFN（ $W_1, W_2$） | $2 \times d \times 4d = 8d^2$ |
| 每層合計（忽略 bias、LN） | $\approx 12d^2$ |
| 全部 Transformer 層 | $\approx 12Ld^2$ |
| 詞嵌入 | $\lvert V\rvert d$ |

**例：GPT-2 small**（ $L=12, d=768, |V|=50257$）： $12 \times 12 \times 768^2 \approx 85\text{M}$，加上嵌入 $\approx 38.6\text{M}$（及 1024 個位置嵌入），總計約 124M ✅。

**訓練 FLOPs** $\approx 6 \times N \times D$（ $N$ 參數量， $D$ 訓練 token 數）：前向 $2ND$、反向 $4ND$。

---

## 7. 完整程式：最小 GPT（PyTorch）

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head, block_size, dropout=0.1):
        super().__init__()
        assert d % n_head == 0
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n_head = n_head
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size))
                                          .view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # (B, h, T, hs)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))           # (B, h, T, T)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))
        # 實務上可直接用 F.scaled_dot_product_attention(q, k, v, is_causal=True)
        # PyTorch 會自動選用 FlashAttention 等高效實作

class Block(nn.Module):
    def __init__(self, d, n_head, block_size, dropout=0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_head, block_size, dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))     # Pre-Norm + 殘差
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, d=384, n_layer=6, n_head=6, dropout=0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, d))   # 可學習絕對位置
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block(d, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight          # weight tying
        self.block_size = block_size

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx) + self.pos_emb[:, :T])
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)                            # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx
```

NumPy 版（含正確性測試）見 [`code/transformer_numpy.py`](../code/transformer_numpy.py)。

---

## 重點整理

- RNN 的問題： $O(n)$ 互動距離、無法平行化 → 改用 self-attention
- **Self-attention**： $\text{softmax}(QK^\top/\sqrt{d_k})V$，每個詞直接與所有詞互動
- 三個必要補丁：**位置編碼**（排列不變性）、**FFN**（非線性）、**causal mask**（不看未來）
- 四個關鍵改良：**multi-head**、**縮放 $\sqrt{d_k}$**、**殘差連接**、**LayerNorm**
- 位置編碼演進：正弦 → 可學習絕對 → 相對 → **RoPE**（只依賴相對位置）
- 三種架構：encoder-only（BERT）、encoder-decoder（T5）、decoder-only（GPT）
- 缺點： $O(n^2)$；系統最佳化（FlashAttention、KV cache、GQA）是現代 LLM 的關鍵
- 參數量 $\approx 12Ld^2$；訓練 FLOPs $\approx 6ND$

## 自我檢測

1. 為什麼 self-attention 需要位置編碼？如果拿掉會怎樣？
2. 證明當 $q, k$ 各分量獨立且變異數為 1 時， $\text{Var}(q^\top k) = d_k$。
3. Causal mask 為什麼讓 Transformer 能平行訓練語言模型？
4. Multi-head attention 的計算量為何與 single-head 相同？
5. 證明 RoPE 下 $\tilde{q}_i^\top\tilde{k}_j$ 只依賴 $j-i$。
6. 計算 $L=24$、 $d=1024$、 $|V| = 50000$ 的 decoder-only Transformer 約有多少參數。
7. KV cache 為什麼能加速推論？它的記憶體成本是多少？
8. Pre-Norm 為什麼比 Post-Norm 好訓練？

<details>
<summary>參考答案</summary>

1. Self-attention 是集合運算，對輸入排列等變；拿掉後模型無法區分「狗咬人」與「人咬狗」，只剩詞袋資訊（causal mask 會提供一點隱含的位置訊號，但很弱）。
2. $\mathbb{E}[q_ik_i] = 0$， $\text{Var}(q_ik_i) = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] = 1$，各項獨立所以變異數相加為 $d_k$。
3. 一次前向就能算出所有位置的預測，每個位置只能看到自己和過去，等價於 $n$ 個獨立的「預測下一個詞」問題，全部用矩陣運算平行完成。
4. 每個 head 的維度是 $d/h$， $h$ 個 head 的 Q/K/V 投影總參數仍為 $d\times d$；分數計算 $h \times n^2 \times d/h = n^2 d$。
5. $\tilde{q}_ i^\top \tilde{k}_ j = q_i^\top R_i^\top R_j k_j$；旋轉矩陣 $R_i^\top = R_{-i}$ 且 $R_{-i}R_j = R_{j-i}$。
6. $12 \times 24 \times 1024^2 \approx 302\text{M}$，加嵌入 $50000\times 1024 \approx 51\text{M}$，共約 353M（GPT-2 medium 約 350M）。
7. 過去 token 的 K/V 不變，快取後每步只需算新 token 的 Q/K/V 與一列注意力；記憶體為 $2 \times L \times n_{\text{kv\_heads}} \times d_{\text{head}} \times n \times$ batch $\times$ 每元素位元組數。
8. Pre-Norm 的殘差路徑是純恆等映射，梯度可以不經任何正規化直接傳到底層；Post-Norm 的每層輸出都經過 LN，深層時梯度容易不穩定，需要 warmup。

</details>

## 延伸閱讀

- Vaswani et al. (2017). *Attention Is All You Need*
- Jay Alammar. *The Illustrated Transformer* / *The Illustrated GPT-2*
- Andrej Karpathy. *Let's build GPT: from scratch, in code, spelled out*；nanoGPT / minGPT（GitHub）
- Phuong & Hutter (2022). *Formal Algorithms for Transformers*——用虛擬碼嚴謹定義每個元件
- Su et al. (2021). *RoFormer*
- Dao et al. (2022). *FlashAttention*
- Xiong et al. (2020). *On Layer Normalization in the Transformer Architecture*（Pre-Norm 分析）
