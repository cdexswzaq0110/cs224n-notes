# 03 神經網路與反向傳播

> 對應講次：W25 / W26 Lecture 3「Backpropagation and Neural Network Basics」
> 核心閱讀：CS224N *Matrix Calculus* 講義；CS231n backprop notes；Rumelhart, Hinton & Williams (1986) *Learning Representations by Back-propagating Errors*；Collobert et al. (2011) *Natural Language Processing (Almost) from Scratch*

## 學習目標

- 了解為何需要非線性、神經網路如何做 NER 視窗分類
- **用矩陣微積分手算一個兩層網路的所有梯度**（作業 A2 第一部分）
- 理解計算圖（computational graph）與反向傳播的一般演算法
- 掌握訓練神經網路的實務技巧：初始化、正規化、Dropout、最佳化器、學習率排程

---

## 1. 從線性分類器到神經網路

### 1.1 線性 softmax 分類器的侷限

$$
p(y \mid x) = \text{softmax}(Wx)_y
$$

決策邊界是**線性的**。很多問題（例如 XOR）線性不可分。

### 1.2 神經網路 = 學習特徵 + 線性分類器

在輸入與 softmax 間加上幾層「線性變換 + 非線性函數」：

$$
h = f(Wx + b), \quad \hat{y} = \text{softmax}(Uh + c)
$$

- 中間層自動學習「好的特徵表示」，讓最後一層的線性分類器能分開資料
- **非線性是關鍵**：若 $f$ 是恆等函數， $U(Wx) = (UW)x$，多層線性等於一層線性

### 1.3 常見激活函數

| 名稱 | 公式 | 導數 | 備註 |
|---|---|---|---|
| Sigmoid | $\sigma(z) = \frac{1}{1+e^{-z}}$ | $\sigma(z)(1-\sigma(z))$ | 輸出 (0,1)；飽和時梯度消失 |
| Tanh | $\tanh(z) = 2\sigma(2z) - 1$ | $1 - \tanh^2(z)$ | 輸出 (−1,1)，零中心 |
| Hard tanh | $\max(-1, \min(1, z))$ | 1 或 0 | 計算便宜 |
| ReLU | $\max(0, z)$ | $\mathbb{1}[z \gt  0]$ | 最常用的預設選擇；有「死亡 ReLU」問題 |
| Leaky ReLU | $\max(0.01z, z)$ | 1 或 0.01 | 解決死亡 ReLU |
| GELU | $z\thinspace\Phi(z)$ | — | BERT、GPT 使用 |
| Swish / SiLU | $z\thinspace\sigma(z)$ | — | LLaMA 的 SwiGLU 使用 |

---

## 2. 範例：NER 視窗分類器

任務：判斷中心詞是否為地名（LOC）。

```
... museums in [Paris] are amazing ...
視窗 x = [x_museums; x_in; x_Paris; x_are; x_amazing] ∈ R^{5d}
```

模型（Collobert & Weston 風格，輸出一個分數）：

$$
\begin{aligned}
z &= Wx + b & W \in \mathbb{R}^{n\times 5d} \cr
h &= f(z) & h \in \mathbb{R}^{n} \cr
s &= u^\top h & s \in \mathbb{R}
\end{aligned}
$$

可用 max-margin 損失 $J = \max(0, 1 - s + s_c)$（ $s_c$ 為損壞視窗的分數），或接 sigmoid 做二元交叉熵。

---

## 3. 手算梯度：一步一步來

### 3.1 計算 $\partial s / \partial b$

由鏈鎖律：

$$
\frac{\partial s}{\partial b} = \frac{\partial s}{\partial h}\frac{\partial h}{\partial z}\frac{\partial z}{\partial b}
$$

逐項計算：
- $\frac{\partial s}{\partial h} = u^\top$（ $1\times n$）
- $\frac{\partial h}{\partial z} = \text{diag}(f'(z))$（ $n\times n$，逐元素函數 → 對角 Jacobian）
- $\frac{\partial z}{\partial b} = I$（ $n \times n$）

相乘：

$$
\frac{\partial s}{\partial b} = u^\top \text{diag}(f'(z))\thinspace I = u^\top \odot f'(z)
$$

### 3.2 重用計算：局部誤差訊號 $\delta$

計算 $\partial s / \partial W$ 時，前兩項 $\frac{\partial s}{\partial h}\frac{\partial h}{\partial z}$ 一模一樣！定義

$$
\delta = \frac{\partial s}{\partial z} = u^\top \odot f'(z) \quad (\text{「上游梯度」，upstream gradient})
$$

則

$$
\frac{\partial s}{\partial b} = \delta, \qquad \frac{\partial s}{\partial W} = \delta \frac{\partial z}{\partial W}
$$

**重用中間結果，就是反向傳播高效的原因。**

### 3.3 計算 $\partial s / \partial W$（形狀慣例）

$W$ 有 $n \times 5d$ 個元素，輸出 $s$ 是純量，所以梯度應為 $n \times 5d$ 矩陣。逐元素看：

$$
z_i = \sum_j W_{ij} x_j + b_i \quad\Rightarrow\quad \frac{\partial z_i}{\partial W_{ij}} = x_j
$$

$W_{ij}$ 只影響 $z_i$，所以

$$
\frac{\partial s}{\partial W_{ij}} = \delta_i x_j \quad\Rightarrow\quad \boxed{\frac{\partial s}{\partial W} = \delta^\top x^\top} \ (n \times 1)(1 \times 5d)
$$

即**上游誤差 × 局部輸入的外積**。這個模式在所有線性層都成立。

### 3.4 對輸入 $x$ 的梯度（用於更新詞向量）

$$
\frac{\partial s}{\partial x} = \delta\thinspace W \quad\Rightarrow\quad (\text{轉成行向量}) \  W^\top \delta^\top \in \mathbb{R}^{5d}
$$

再切成 5 段，分別加到 5 個詞向量的梯度上。

### 3.5 Jacobian 慣例 vs 形狀慣例

| | Jacobian 慣例 | 形狀慣例（shape convention） |
|---|---|---|
| $\partial s/\partial W$ 的形狀 | $1 \times (n \cdot 5d)$ 攤平 | $n \times 5d$，與 $W$ 同形 |
| 優點 | 鏈鎖律直接相乘 | 寫程式直接做 $W \leftarrow W - \alpha \nabla W$ |
| 建議 | 推導過程用 | **最終答案**用 |

> 💡 **小訣竅**：先用 Jacobian 慣例推到最後，再轉置成形狀慣例；或直接用 shape matching 猜，然後做 gradient check。

---

## 4. 反向傳播（Backpropagation）一般化

### 4.1 計算圖

把運算拆成一個個節點組成的有向無環圖（DAG）：
- **前向傳播（forward）**：依拓撲順序計算每個節點的值
- **反向傳播（backward）**：依**反拓撲順序**，每個節點接收上游梯度、乘以局部梯度、往下傳

```
   x ──┐
       ├─(×W)─→ Wx ──(+b)──→ z ──(f)──→ h ──(·u)──→ s
   W ──┘                b ─┘                u ─┘
```

### 4.2 單一節點的規則

$$
\underbrace{\frac{\partial s}{\partial \text{input}}}_{\text{下游梯度}} = \underbrace{\frac{\partial s}{\partial \text{output}}}_{\text{上游梯度}} \times \underbrace{\frac{\partial\thinspace \text{output}}{\partial\thinspace \text{input}}}_{\text{局部梯度}}
$$

### 4.3 常見節點的「梯度直覺」

| 運算 | 反向行為 |
|---|---|
| 加法 $+$ | **分配器**：上游梯度原封不動地複製給所有輸入 |
| 乘法 $\times$ | **交換器**： $a$ 的梯度 = 上游 × $b$， $b$ 的梯度 = 上游 × $a$ |
| $\max$ | **路由器**：梯度只流向最大的那個輸入，其餘為 0 |
| 分支（一個變數用多次） | **梯度相加**（多變數鏈鎖律） |

### 4.4 範例： $f(x,y,z) = (x+y)\max(y,z)$， $x=1,y=2,z=0$

前向： $a = x+y = 3$， $b = \max(y,z) = 2$， $f = ab = 6$。

反向：
- $\partial f/\partial a = b = 2$， $\partial f/\partial b = a = 3$
- $\partial f/\partial x = 2 \cdot 1 = 2$
- $\partial f/\partial y = \underbrace{2 \cdot 1}_ {\text{經 } a} + \underbrace{3 \cdot 1}_ {\text{經 } b,\  y\gt z} = 5$（**分支要相加！**）
- $\partial f/\partial z = 3 \cdot 0 = 0$

### 4.5 一般演算法

```
前向：
  for node in topological_order:
      node.value = node.op(*[p.value for p in node.parents])

反向：
  output.grad = 1
  for node in reverse_topological_order:
      for parent in node.parents:
          parent.grad += node.grad * ∂node/∂parent      # 注意是 +=
```

**複雜度**：若前向與局部梯度都正確實作，反向傳播的複雜度與前向**同階**（big-O 相同）。這正是它優於「對每個參數分別做數值微分」之處。

現代框架（PyTorch、JAX）自動完成這件事——**自動微分（automatic differentiation）**。CMU 10-414 會教你從頭實作一個。

### 4.6 為什麼還要學手算？

> “Yes you should understand backprop.” — Andrej Karpathy

反向傳播是**有漏洞的抽象（leaky abstraction）**：
- Sigmoid/tanh 飽和 → 梯度消失
- ReLU 死亡 → 某些神經元永遠不更新
- RNN 梯度爆炸 → 需要梯度裁剪（第 06 章）
理解梯度怎麼流，才能除錯。

---

## 5. 訓練神經網路的實務技巧

### 5.1 參數初始化

- **絕對不能全部初始化為 0**：對稱性無法打破，每個神經元學到一樣的東西
- 小隨機數： $\mathcal{U}(-r, r)$ 或 $\mathcal{N}(0, \sigma^2)$
- **Xavier / Glorot 初始化**（適合 tanh）：

$$
\text{Var}(W_{ij}) = \frac{2}{n_{\text{in}} + n_{\text{out}}}
$$

- **Kaiming / He 初始化**（適合 ReLU）： $\text{Var}(W_{ij}) = \frac{2}{n_{\text{in}}}$
- 偏差通常初始化為 0
- 目標：讓各層的激活值與梯度的變異數大致維持不變，不爆炸也不消失

### 5.2 正規化（Regularization）

**L2 正規化 / Weight decay**：

$$
J_{\text{reg}}(\theta) = J(\theta) + \lambda \sum_k \theta_k^2
$$

防止過擬合（overfitting）。注意：大模型時代的「過擬合」概念變得微妙，但正規化仍廣泛使用。

### 5.3 Dropout（Srivastava, Hinton et al. 2014）

訓練時以機率 $p$ 把每個神經元的輸出設為 0：

$$
h_{\text{train}} = \frac{m \odot h}{1-p}, \quad m_i \sim \text{Bernoulli}(1-p)
$$

除以 $1-p$ 稱為 **inverted dropout**，讓期望值不變，測試時直接用 $h$ 不需要縮放。

為什麼有效：
- 防止特徵間的**共同適應（co-adaptation）**
- 可視為大量子網路的**集成（ensemble）**
- 等價於一種強力的特徵相依正規化

### 5.4 向量化（Vectorization）

```python
# ❌ 慢：用 Python 迴圈
for i in range(N):
    out[i] = W @ x[i]
# ✅ 快：一次矩陣乘法
out = X @ W.T
```

GPU 上差距可達百倍以上。**永遠用矩陣運算取代迴圈。**

### 5.5 最佳化器

- **SGD**：簡單，但需要仔細調學習率
- **SGD + Momentum**：累積歷史梯度方向，加速收斂、減少震盪
- **Adagrad / RMSprop / Adam / AdamW**：每個參數有自己的自適應學習率。**NLP 中 AdamW 是預設首選**
- Adam 常見設定： $\beta_1 = 0.9$, $\beta_2 = 0.999$（LLM 常用 0.95）, $\epsilon = 10^{-8}$

### 5.6 學習率排程

- 固定學習率：簡單但非最佳
- **Warmup + Decay**：先線性增加（warmup）再衰減，Transformer 訓練的標準做法
- 每個 epoch 減半（step decay）、cosine decay、 $\text{lr} = \text{lr}_0 e^{-kt}$
- 太大 → 發散；太小 → 收斂慢、卡在差的區域

---

## 6. 程式實作：手寫兩層網路 + 梯度檢查

```python
import numpy as np

def forward_backward(X, y, W1, b1, W2, b2):
    """
    X: (N, D), y: (N,) 類別索引
    W1: (D, H), b1: (H,), W2: (H, C), b2: (C,)
    使用 ReLU 隱藏層 + softmax 交叉熵
    """
    N = X.shape[0]
    # ---- forward ----
    z1 = X @ W1 + b1                    # (N, H)
    h1 = np.maximum(0, z1)              # ReLU
    logits = h1 @ W2 + b2               # (N, C)
    logits -= logits.max(1, keepdims=True)
    probs = np.exp(logits); probs /= probs.sum(1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y]).mean()

    # ---- backward ----
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1
    dlogits /= N                        # ŷ - y，並對 batch 取平均
    dW2 = h1.T @ dlogits                # (H, C)  外積之和
    db2 = dlogits.sum(0)
    dh1 = dlogits @ W2.T                # (N, H)  往下傳
    dz1 = dh1 * (z1 > 0)                # ReLU 的局部梯度
    dW1 = X.T @ dz1
    db1 = dz1.sum(0)
    return loss, (dW1, db1, dW2, db2)
```

數值梯度檢查見 [`code/gradcheck.py`](../code/gradcheck.py)。相對誤差 $\lt  10^{-7}$ 通常表示正確， $\gt  10^{-3}$ 幾乎一定有 bug。

---

## 重點整理

- 非線性讓神經網路能學習非線性決策邊界；沒有非線性，多層 = 一層
- 線性層 $z = Wx + b$ 的梯度： $\partial J/\partial W = \delta x^\top$、 $\partial J/\partial b = \delta$、 $\partial J/\partial x = W^\top\delta$
- 逐元素激活的反向傳播 = 乘上 $f'(z)$（Hadamard 積）
- 反向傳播 = 計算圖上依反拓撲順序套用鏈鎖律；變數分支時梯度**相加**
- 實務：Kaiming/Xavier 初始化、Dropout、AdamW、warmup + decay
- 一定要做 gradient check

## 自我檢測

1. 為什麼不能把所有權重初始化為 0？
2. 計算圖中，一個變數被用了三次，其梯度怎麼算？
3. 證明 Sigmoid 的導數為 $\sigma(z)(1-\sigma(z))$，並說明其最大值為何導致深層網路梯度消失。
4. Dropout 在測試時如何處理？為什麼要除以 $1-p$？
5. 對 $J = \text{CE}(y, \text{softmax}(W_2 \text{ReLU}(W_1 x)))$，寫出 $\partial J/\partial W_1$。

<details>
<summary>參考答案</summary>

1. 所有隱藏神經元會計算相同的輸出與相同的梯度，更新後仍相同，對稱性永遠無法打破，等於只有一個神經元。
2. 三條路徑的梯度相加（多變數鏈鎖律）。
3. $\sigma'(z) = \frac{e^{-z}}{(1+e^{-z})^2} = \sigma(z)\cdot\frac{e^{-z}}{1+e^{-z}} = \sigma(z)(1-\sigma(z))$；最大值在 $z=0$ 時為 $0.25$，每過一層梯度至少縮小 4 倍，深層網路梯度指數衰減。
4. 測試時不 dropout、直接使用全部神經元。訓練時除以 $1-p$（inverted dropout）讓訓練與測試的期望輸出一致，測試時就不必再縮放。
5. 令 $z_1 = W_1x$、 $h = \text{ReLU}(z_1)$、 $\delta_2 = \hat{y} - y$，則 $\delta_1 = (W_2^\top \delta_2)\odot \mathbb{1}[z_1 \gt  0]$， $\partial J/\partial W_1 = \delta_1 x^\top$。

</details>

## 延伸閱讀

- Kevin Clark, *Computing Neural Network Gradients*（CS224N 講義）
- Karpathy (2016). *Yes you should understand backprop*（Medium）
- CS231n: *Backpropagation, Intuitions*
- Glorot & Bengio (2010). *Understanding the difficulty of training deep feedforward neural networks*
