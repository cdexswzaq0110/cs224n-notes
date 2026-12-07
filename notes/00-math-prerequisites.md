# 00 數學與工具先備知識

> 對應：Python Review Session、PyTorch Tutorial Session
> 這章把整門課會反覆用到的數學工具一次整理好。之後章節遇到時可以回來查。

## 學習目標

- 熟悉向量、矩陣的形狀（shape）思維，能快速檢查維度是否對得上
- 會用機率語言描述語言模型：條件機率、連鎖律、最大概似估計
- 理解 softmax、交叉熵（cross-entropy）、KL 散度並能推導其梯度
- 會做基本的矩陣微積分（Jacobian、鏈鎖律）
- 會用 NumPy 的廣播（broadcasting）與 PyTorch 的 autograd

---

## 1. 線性代數

### 1.1 記號慣例

本共筆採用以下慣例（與 CS224N 投影片一致）：

| 記號 | 意義 | 形狀 |
|---|---|---|
| $x$ | 純量 | — |
| $\boldsymbol{x}$ 或 $x$ | 行向量（column vector） | $\mathbb{R}^{d}$ 即 $d \times 1$ |
| $W$ | 矩陣 | $\mathbb{R}^{m \times n}$ |
| $W_{ij}$ | 第 $i$ 列第 $j$ 行的元素 | — |
| $x^\top$ | 轉置 | $1 \times d$ |
| $\odot$ | 逐元素乘積（Hadamard product） | 形狀相同 |
| $\lVert x\rVert_2$ | L2 範數 $\sqrt{\sum_i x_i^2}$ | — |

> 💡 **實作上的差異**：數學推導常用「行向量」，但 PyTorch/NumPy 中一個 batch 通常是 $X \in \mathbb{R}^{B \times d}$（每一**列**是一個樣本），所以線性層寫成 $XW^\top + b$ 或 $XW + b$。推導完一定要再檢查一次形狀。

### 1.2 內積與餘弦相似度

$$
u^\top v = \sum_{i=1}^{d} u_i v_i = \Vert u\Vert\Vert v\Vert\cos\theta
$$

$$
\text{cos\_sim}(u, v) = \frac{u^\top v}{\Vert u\Vert\thinspace\Vert v\Vert} \in [-1, 1]
$$

- 詞向量的相似度幾乎都用餘弦相似度（第 01、02 章）。
- Attention 的分數本質上就是 query 和 key 的內積（第 06、07 章）。

### 1.3 矩陣乘法的三種看法

給定 $A \in \mathbb{R}^{m\times n}, B \in \mathbb{R}^{n \times p}$， $C = AB \in \mathbb{R}^{m \times p}$：

1. **內積觀點**： $C_{ij} = a_i^\top b_j$（ $A$ 的第 $i$ 列與 $B$ 的第 $j$ 行做內積）
2. **行的線性組合**： $C$ 的每一行是 $A$ 各行的線性組合，係數來自 $B$ 的對應行
3. **外積和**： $C = \sum_{k=1}^{n} A_{:,k} B_{k,:}$（rank-1 矩陣的和）——推導梯度時特別好用

### 1.4 特徵分解與 SVD

任何矩陣 $X \in \mathbb{R}^{m \times n}$ 都可分解為

$$
X = U \Sigma V^\top
$$

- $U \in \mathbb{R}^{m\times m}$、 $V \in \mathbb{R}^{n \times n}$ 為正交矩陣， $\Sigma$ 對角線上是由大到小的奇異值 $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$。
- **截斷 SVD（truncated SVD）**：只保留前 $k$ 個奇異值， $X_k = U_k \Sigma_k V_k^\top$ 是 Frobenius 範數下最佳的 rank- $k$ 近似（Eckart–Young 定理）。
- 在第 02 章會用 SVD 對共現矩陣降維得到詞向量；第 10 章的 LoRA 則是「假設權重更新是低秩的」。

---

## 2. 機率與統計

### 2.1 連鎖律與語言模型

一個句子 $w_1, w_2, \dots, w_T$ 的機率可以用**機率連鎖律**展開：

$$
P(w_1, \dots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_1, \dots, w_{t-1})
$$

這是所有**自迴歸語言模型（autoregressive language model）**——從 n-gram、RNN 到 GPT——的共同基礎。差別只在於如何建模 $P(w_t \mid w_{\lt t})$。

### 2.2 最大概似估計（MLE）

給定資料 $\mathcal{D}$ 與參數 $\theta$，MLE 找

$$
\theta^\ast = \arg\max_\theta \prod_{x\in\mathcal{D}} P_\theta(x) = \arg\min_\theta \  -\sum_{x\in \mathcal{D}} \log P_\theta(x)
$$

取對數有三個好處：連乘變連加、數值較穩定（避免 underflow）、梯度好算。**負對數概似（negative log-likelihood, NLL）就是我們最常最小化的損失函數。**

### 2.3 Softmax

將任意實數向量（logits） $z \in \mathbb{R}^K$ 轉成機率分布：

$$
\text{softmax}(z)_i = \frac{\exp(z_i)}{\sum_{j=1}^{K}\exp(z_j)}
$$

性質：
- 輸出非負且和為 1
- **平移不變**： $\text{softmax}(z + c\mathbf{1}) = \text{softmax}(z)$。實作時減去 $\max_j z_j$ 防止 overflow：

```python
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)   # 數值穩定技巧
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
```

- **溫度（temperature）**： $\text{softmax}(z/\tau)$。 $\tau \to 0$ 趨近 argmax（one-hot）， $\tau \to \infty$ 趨近均勻分布。LLM 取樣時的 temperature 參數就是這個。

### 2.4 交叉熵與 KL 散度

真實分布 $p$、模型分布 $q$：

$$
H(p, q) = -\sum_i p_i \log q_i
\qquad
D_{\mathrm{KL}}(p \thinspace\Vert\thinspace q) = \sum_i p_i \log\frac{p_i}{q_i} = H(p,q) - H(p)
$$

- 分類問題中 $p$ 是 one-hot（正確類別 $y$），所以交叉熵退化為 $-\log q_y$，也就是 NLL。
- 因為 $H(p)$ 與模型無關，**最小化交叉熵 ⇔ 最小化 KL 散度**。
- KL 散度**不對稱**： $D_{\mathrm{KL}}(p\Vert q) \ne D_{\mathrm{KL}}(q\Vert p)$。第 09 章 RLHF 中的 KL 懲罰項會再遇到。

### 2.5 Softmax + 交叉熵的梯度（必背！）

設 $\hat{y} = \text{softmax}(z)$， $y$ 為 one-hot， $J = -\sum_i y_i \log \hat{y}_i$，則

$$
\boxed{\frac{\partial J}{\partial z} = \hat{y} - y}
$$

**推導**： $J = -z_c + \log\sum_j \exp(z_j)$（ $c$ 為正確類別），

$$
\frac{\partial J}{\partial z_i} = -\mathbb{1}[i = c] + \frac{\exp(z_i)}{\sum_j \exp(z_j)} = \hat{y}_i - y_i
$$

這個結果在 word2vec（第 01 章）、所有分類器、語言模型中都會用到。直覺：「預測機率 − 真實機率」，預測越準梯度越小。

### 2.6 困惑度（Perplexity）

語言模型的標準評估指標：

$$
\text{PPL} = \exp\left(-\frac{1}{T}\sum_{t=1}^{T}\log P(w_t \mid w_{\lt t})\right)
$$

即平均 NLL 取指數。直覺：模型在每一步「平均在幾個詞之間猶豫」。均勻猜測詞彙表 $|V|$ 個詞時 PPL $= |V|$。

---

## 3. 矩陣微積分

### 3.1 梯度、Jacobian

| 函數 | 導數 | 形狀 |
|---|---|---|
| $f: \mathbb{R}^n \to \mathbb{R}$ | 梯度 $\nabla_x f$ | $n$（與 $x$ 同形） |
| $f: \mathbb{R}^n \to \mathbb{R}^m$ | Jacobian $\frac{\partial f}{\partial x}$， $J_{ij} = \frac{\partial f_i}{\partial x_j}$ | $m \times n$ |

**形狀慣例（shape convention）**：CS224N 規定「損失對參數的梯度與參數同形」，例如 $\frac{\partial J}{\partial W}$ 與 $W$ 同形。這不是嚴格的 Jacobian 慣例，但最方便寫程式。

### 3.2 常用公式

| 式子 | 導數 |
|---|---|
| $z = Wx$ | $\frac{\partial z}{\partial x} = W$ |
| $z = x^\top W$ | $\frac{\partial z}{\partial x} = W^\top$ |
| $z = x$ | $\frac{\partial z}{\partial x} = I$ |
| $z = f(x)$（逐元素） | $\frac{\partial z}{\partial x} = \text{diag}(f'(x))$ |
| $s = u^\top h$ | $\frac{\partial s}{\partial h} = u^\top$、 $\frac{\partial s}{\partial u} = h^\top$ |
| $z = Wx$，已知 $\delta = \frac{\partial J}{\partial z}$ | $\frac{\partial J}{\partial W} = \delta\thinspace x^\top$（外積！） |

### 3.3 鏈鎖律

$$
\frac{\partial J}{\partial x} = \frac{\partial J}{\partial z}\frac{\partial z}{\partial x}
$$

多變數時是 Jacobian 相乘。逐元素函數的 Jacobian 是對角矩陣，所以乘上它等價於逐元素乘： $\delta \odot f'(x)$。**反向傳播就是有系統地套用鏈鎖律**（第 03 章詳細推導）。

### 3.4 小技巧：用形狀猜梯度

不確定 $\frac{\partial J}{\partial W}$ 怎麼寫時，先寫出各項形狀：
- $W \in \mathbb{R}^{m\times n}$、 $x \in \mathbb{R}^{n}$、 $\delta = \partial J/\partial z \in \mathbb{R}^{m}$
- 要拼出 $m \times n$，唯一可能是 $\delta x^\top$。

這招叫 **shape matching**，考試與作業都非常好用，但最後要用數值梯度檢查（gradient check）確認。

---

## 4. 最佳化

### 4.1 梯度下降

$$
\theta \leftarrow \theta - \alpha \nabla_\theta J(\theta)
$$

- **批次梯度下降**：用全部資料算梯度，太慢
- **隨機梯度下降（SGD）**：每次用一個或一小批（mini-batch）樣本估計梯度，是深度學習的標準做法
- **Adam**：結合動量與自適應學習率，是 NLP 中最常用的最佳化器（Transformer 訓練多用 AdamW）

Adam 更新式：

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \cr
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \cr
\hat{m}_t &= m_t/(1-\beta_1^t), \quad \hat{v}_t = v_t/(1-\beta_2^t) \cr
\theta_t &= \theta_{t-1} - \alpha\thinspace \hat{m}_t/(\sqrt{\hat{v}_t}+\epsilon)
\end{aligned}
$$

AdamW 把 weight decay 從梯度中「解耦」出來： $\theta_t \leftarrow \theta_t - \alpha\lambda\theta_{t-1}$。

### 4.2 數值梯度檢查

$$
\frac{\partial J}{\partial \theta_i} \approx \frac{J(\theta + h e_i) - J(\theta - h e_i)}{2h}, \quad h \approx 10^{-4}
$$

中央差分誤差為 $O(h^2)$。作業 A2 會要你用這招驗證自己推導的梯度。實作見 [`code/gradcheck.py`](../code/gradcheck.py)。

---

## 5. NumPy 與 PyTorch 速查

### 5.1 廣播（Broadcasting）規則

從最後一維往前對齊，每一維要嘛相等、要嘛其中一個是 1：

```python
X = np.random.randn(32, 100)   # (B, d)
b = np.random.randn(100)       # (d,)
Y = X + b                      # (32, 100) ← b 被廣播到每一列
```

### 5.2 PyTorch 最小訓練迴圈

```python
import torch, torch.nn as nn

model = nn.Sequential(nn.Linear(100, 64), nn.ReLU(), nn.Linear(64, 5))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss()        # 內含 log-softmax，輸入請給 logits！

for epoch in range(10):
    for X, y in loader:                # X: (B, 100), y: (B,) 類別索引
        logits = model(X)              # (B, 5)
        loss = loss_fn(logits, y)
        opt.zero_grad()                # 1. 清空舊梯度
        loss.backward()                # 2. 反向傳播
        opt.step()                     # 3. 更新參數
```

常見錯誤：
1. 忘記 `zero_grad()` → 梯度會累加
2. 對 `CrossEntropyLoss` 傳入已經 softmax 過的機率 → 等於做了兩次 softmax
3. 評估時忘記 `model.eval()` 與 `torch.no_grad()` → Dropout 仍啟用、浪費記憶體

---

## 重點整理

- 語言模型 = 用連鎖律把句子機率拆成一連串條件機率
- 訓練 = 最小化負對數概似 = 最小化交叉熵 = 最小化 KL 散度
- **softmax + 交叉熵的梯度 = $\hat{y} - y$**，務必熟記
- 推導梯度時保持「梯度與參數同形」，用 shape matching 輔助，最後用數值梯度驗證
- Perplexity = exp(平均 NLL)，越低越好

## 自我檢測

1. 若 $z \in \mathbb{R}^{K}$， $\text{softmax}(z)$ 的 Jacobian 是什麼？
2. 為什麼最小化交叉熵等於最小化 KL 散度？
3. 一個語言模型在測試集上的平均 NLL 是 3.0（自然對數），它的 perplexity 是多少？
4. $z = Wx + b$， $W \in \mathbb{R}^{m \times n}$，已知 $\delta = \partial J/\partial z$，求 $\partial J/\partial W$、 $\partial J / \partial b$、 $\partial J/\partial x$。

<details>
<summary>參考答案</summary>

1. $\frac{\partial \hat{y}_i}{\partial z_j} = \hat{y}_i(\mathbb{1}[i=j] - \hat{y}_j)$，矩陣形式為 $\text{diag}(\hat{y}) - \hat{y}\hat{y}^\top$。
2. $D_{\mathrm{KL}}(p\Vert q) = H(p,q) - H(p)$，而 $H(p)$ 只與資料有關、不含模型參數。
3. $e^{3.0} \approx 20.1$。
4. $\partial J/\partial W = \delta x^\top$（ $m\times n$）、 $\partial J/\partial b = \delta$、 $\partial J/\partial x = W^\top \delta$。

</details>

## 延伸閱讀

- CS224N 官方 *Matrix Calculus* 講義（課程網頁 Lecture 3 readings）
- Kevin Clark, *Computing Neural Network Gradients*（CS224N 講義）
- *Dive into Deep Learning* 附錄：數學基礎
