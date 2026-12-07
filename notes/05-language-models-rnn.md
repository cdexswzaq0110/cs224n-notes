# 05 語言模型與循環神經網路（RNN）

> 對應講次：W25 Lecture 5「Basic Sequence Models to RNNs」；W26 Lecture 4「Language Models and RNNs」
> 核心閱讀：Jurafsky & Martin Ch. 3（N-gram Language Models）；Karpathy *The Unreasonable Effectiveness of Recurrent Neural Networks*；Goodfellow et al. *Deep Learning* §10.1–10.2；Bengio et al. (2003) *A Neural Probabilistic Language Model*

## 學習目標

- 精確定義語言模型（language model, LM）
- 理解 n-gram 模型的原理、稀疏性問題與平滑方法
- 理解固定視窗神經語言模型的優缺點
- 掌握 RNN 的前向計算、訓練方式（teacher forcing）、BPTT
- 會計算 perplexity，並理解 RNN 語言模型如何生成文字

---

## 1. 什麼是語言模型？

**語言模型**：預測下一個詞的機率分布。給定序列 $x^{(1)}, \dots, x^{(t)}$，

$$
P\big(x^{(t+1)} \mid x^{(t)}, \dots, x^{(1)}\big), \quad x^{(t+1)} \in V
$$

等價地，語言模型為一段文字指派機率（見第 00 章連鎖律）：

$$
P(x^{(1)}, \dots, x^{(T)}) = \prod_{t=1}^{T} P(x^{(t)} \mid x^{(t-1)}, \dots, x^{(1)})
$$

**你每天都在用**：手機輸入法的下一字建議、搜尋引擎自動補全、ChatGPT。

> 💡 語言模型是 NLP 的**基準任務（benchmark task）**，也是許多任務的**子元件**：語音辨識、手寫辨識、拼字校正、機器翻譯、摘要……而在 LLM 時代，「預測下一個詞」本身就成了通往通用智慧的訓練目標。

---

## 2. N-gram 語言模型

### 2.1 馬可夫假設

**n-gram**：連續 $n$ 個詞的區塊。unigram、bigram、trigram、4-gram……

假設下一個詞只依賴前 $n-1$ 個詞：

$$
P(x^{(t+1)} \mid x^{(t)}, \dots, x^{(1)}) \approx P(x^{(t+1)} \mid x^{(t)}, \dots, x^{(t-n+2)})
$$

### 2.2 用計數估計（MLE）

$$
P(x^{(t+1)} \mid x^{(t)}, \dots, x^{(t-n+2)}) = \frac{\text{count}(x^{(t-n+2)}, \dots, x^{(t)}, x^{(t+1)})}{\text{count}(x^{(t-n+2)}, \dots, x^{(t)})}
$$

**例（4-gram）**：「as the proctor started the clock, the students opened their ___」

只看最後 3 個詞 "students opened their"：
- "students opened their" 出現 1000 次
- "students opened their books" 出現 400 次 → $P(\text{books}\mid\cdot) = 0.4$
- "students opened their exams" 出現 100 次 → $P(\text{exams}\mid\cdot) = 0.1$

問題：丟掉了 "proctor"、"clock" 這些暗示「考試」的上下文！

### 2.3 稀疏性問題（Sparsity）

1. **分子為 0**：「students opened their petri-dishes」從沒出現過 → 機率 0
   - 解法：**平滑（smoothing）**，例如 add- $\delta$（Laplace）平滑，對每個詞的計數加上小值 $\delta$
2. **分母為 0**：「students opened their」從沒出現過 → 無法計算
   - 解法：**退避（backoff）**，改用 "opened their" 估計
   - 更好的方法：Kneser-Ney smoothing、interpolation

**增加 $n$ 會讓稀疏性更嚴重**，一般 $n \le 5$。

### 2.4 儲存問題

需要儲存語料中所有 n-gram 的計數。 $n$ 越大、語料越大，模型越大。

### 2.5 用 n-gram 生成文字

取樣（sampling）：不斷從條件分布抽下一個詞。Trigram 在 Reuters 語料上生成的文字：

> today the price of gold per ton , while production of shoe lasts and shoe industry , the bank intervened just after it considered and rejected an imf demand ...

**局部通順，但整體不連貫**——需要更長的上下文。

---

## 3. 固定視窗神經語言模型（Bengio et al. 2003）

用前 $n$ 個詞（固定視窗）預測下一個詞：

$$
\begin{aligned}
e &= [e^{(1)}; e^{(2)}; e^{(3)}; e^{(4)}] & \text{（詞向量串接）} \cr
h &= f(We + b_1) & \text{（隱藏層）} \cr
\hat{y} &= \text{softmax}(Uh + b_2) \in \mathbb{R}^{|V|} & \text{（輸出分布）}
\end{aligned}
$$

**相較 n-gram 的改進**：
- ✅ 沒有稀疏性問題（相似的詞有相似的向量，能泛化到沒見過的組合）
- ✅ 不需要儲存所有 n-gram

**剩下的問題**：
- ❌ 視窗固定且太小
- ❌ 放大視窗會讓 $W$ 變大
- ❌ $x^{(1)}$ 與 $x^{(2)}$ 乘上 $W$ 中**完全不同的權重**——處理輸入的方式**不對稱**，無法共享「如何處理一個詞」的知識

👉 我們需要一個能處理**任意長度**輸入、且**共享權重**的架構。

---

## 4. 循環神經網路（RNN）

### 4.1 核心想法

**重複使用同一組權重 $W$**，逐步讀入序列，維護一個**隱藏狀態（hidden state）** 作為「記憶」。

$$
\begin{aligned}
e^{(t)} &= E\thinspace x^{(t)} & \text{（詞嵌入）} \cr
h^{(t)} &= \sigma\left(W_h h^{(t-1)} + W_e e^{(t)} + b_1\right) & \text{（隱藏狀態）} \cr
\hat{y}^{(t)} &= \text{softmax}\left(U h^{(t)} + b_2\right) \in \mathbb{R}^{|V|} & \text{（輸出分布）}
\end{aligned}
$$

$h^{(0)}$ 是初始隱藏狀態（通常為零向量或可學習參數）。

```
         ŷ(1)      ŷ(2)      ŷ(3)      ŷ(4)
          ↑ U       ↑ U       ↑ U       ↑ U
h(0) →W_h h(1) →W_h h(2) →W_h h(3) →W_h h(4)
          ↑ W_e     ↑ W_e     ↑ W_e     ↑ W_e
         e(1)      e(2)      e(3)      e(4)
          |         |         |         |
         the    students    opened    their
```

### 4.2 RNN 的優缺點

**優點**：
- 可以處理**任意長度**的輸入
- 第 $t$ 步的計算理論上可以使用**很多步之前**的資訊
- 模型大小不隨輸入長度增加
- 每個時間步使用**相同權重** → 處理輸入具有對稱性

**缺點**：
- **循環計算很慢**：必須依序計算 $h^{(1)}, h^{(2)}, \dots$，**無法在時間維度上平行化**
- 實務上很難取得**很多步之前**的資訊（梯度消失，見第 06 章）

---

## 5. 訓練 RNN 語言模型

### 5.1 損失函數

1. 準備大量文字 $x^{(1)}, \dots, x^{(T)}$
2. 輸入 RNN，計算每一步的輸出分布 $\hat{y}^{(t)}$
3. 第 $t$ 步的損失 = 預測分布與真實下一個詞 $x^{(t+1)}$ 的交叉熵：

$$
J^{(t)}(\theta) = \text{CE}(y^{(t)}, \hat{y}^{(t)}) = -\sum_{w\in V} y^{(t)}_w \log \hat{y}^{(t)}_w = -\log \hat{y}^{(t)}_{x^{(t+1)}}
$$

4. 平均整個訓練集：

$$
J(\theta) = \frac{1}{T}\sum_{t=1}^{T} J^{(t)}(\theta)
$$

### 5.2 Teacher Forcing

訓練時，**每一步的輸入都是真實的上一個詞**（而不是模型自己的預測）。這叫 teacher forcing。
- 優點：訓練穩定、可平行計算損失
- 缺點：**曝光偏差（exposure bias）**——訓練時沒看過自己犯的錯，生成時錯誤會累積

### 5.3 實務：截斷 + mini-batch

對整個語料計算 $J(\theta)$ 太貴，實務上把語料切成長度 $L$（如 100–512）的片段，用 SGD 對 mini-batch 的片段計算梯度並更新。

---

## 6. 時間反向傳播（BPTT）

### 6.1 重複權重的梯度

$W_h$ 在每一步都被使用。根據多變數鏈鎖律（第 03 章「分支梯度相加」）：

$$
\boxed{\frac{\partial J^{(t)}}{\partial W_h} = \sum_{i=1}^{t} \left.\frac{\partial J^{(t)}}{\partial W_h}\right|_{(i)}}
$$

**重複權重的梯度 = 每次出現時的梯度總和。**

### 6.2 推導（以 $h^{(t)} = \tanh(W_h h^{(t-1)} + W_e e^{(t)} + b)$ 為例）

定義 $\delta^{(t)} = \partial J / \partial h^{(t)}$。從最後一步往回：

$$
\delta^{(t-1)} = \underbrace{\frac{\partial J^{(t-1)}}{\partial h^{(t-1)}}}_{\text{該步自己的輸出}} + \underbrace{W_h^\top \left(\delta^{(t)} \odot (1 - (h^{(t)})^2)\right)}_{\text{從未來傳回來的}}
$$

$W_h$ 的總梯度：

$$
\frac{\partial J}{\partial W_h} = \sum_{t} \left(\delta^{(t)} \odot (1-(h^{(t)})^2)\right) {h^{(t-1)}}^\top
$$

這就是 **Backpropagation Through Time（BPTT）**：把 RNN 在時間上展開成一個很深的前饋網路，然後做一般的反向傳播。

### 6.3 截斷 BPTT（Truncated BPTT）

實務上每 $k$ 步（如 20–100）就截斷梯度，避免記憶體與計算爆炸。前一段的隱藏狀態**值**仍會傳給下一段，但**梯度**不會傳回去（PyTorch 中用 `h = h.detach()`）。

---

## 7. 用 RNN 生成文字

```
h(0) → [RNN] → ŷ(1) ─sample→ "favorite" ─┐
                                          ↓
              [RNN] → ŷ(2) ─sample→ "season" ─┐
                                              ↓
                      [RNN] → ŷ(3) ─sample→ "is" ...
```

將上一步取樣的詞作為下一步的輸入（自迴歸），直到產生 `<EOS>`。

Karpathy 的著名實驗：在莎士比亞、Linux 原始碼、LaTeX、Obama 演講上訓練字元級（character-level）RNN，生成的文字「看起來很像」但語意不連貫。

### 7.1 解碼策略

| 策略 | 做法 | 特色 |
|---|---|---|
| Greedy | 每步取機率最大的詞 | 簡單，但容易重複、無聊 |
| 純取樣 | 從 $\hat{y}^{(t)}$ 隨機抽樣 | 多樣，但可能產生胡言亂語 |
| Temperature | 從 $\text{softmax}(z/\tau)$ 取樣 | $\tau\lt 1$ 較保守， $\tau\gt 1$ 較多樣 |
| Top- $k$ | 只從前 $k$ 個詞中取樣 | 截斷長尾 |
| Top- $p$（Nucleus） | 只從累積機率達 $p$ 的最小集合中取樣 | 動態截斷，最常用 |
| Beam search | 保留 $k$ 個最佳候選序列 | 用於翻譯等有「正確答案」的任務（第 06 章） |

---

## 8. 評估：Perplexity

$$
\text{perplexity} = \prod_{t=1}^{T}\left(\frac{1}{P_{\text{LM}}(x^{(t+1)} \mid x^{(t)}, \dots, x^{(1)})}\right)^{1/T} = \exp\left(\frac{1}{T}\sum_{t=1}^{T} -\log \hat{y}^{(t)}_{x^{(t+1)}}\right) = \exp(J(\theta))
$$

**越低越好**。歷史上的進展（One Billion Word benchmark，課堂投影片引用的數據）：

| 模型 | Perplexity |
|---|---|
| Interpolated Kneser-Ney 5-gram | ~67 |
| RNN-1024 + MaxEnt 9-gram | ~51 |
| LSTM-2048 | ~44 |
| 2-layer LSTM-8192 | ~30 |
| Ensemble of LSTMs | ~23 |

（數據來自 Facebook AI Research 2016 年的部落格文章，數字為約略值）

---

## 9. RNN 的其他應用

- **序列標註**：詞性標註、NER（每個時間步輸出一個標籤）
- **句子分類**：情感分析，用最後的隱藏狀態 $h^{(T)}$ 或所有 $h^{(t)}$ 的 element-wise max/mean 當作句子表示
- **編碼器（encoder）**：問答、機器翻譯（第 06 章）
- **條件語言模型（conditional LM）**：語音辨識、摘要、翻譯——根據某個條件生成文字

---

## 10. 程式實作：字元級 RNN 語言模型

```python
import torch, torch.nn as nn, torch.nn.functional as F

class CharRNN(nn.Module):
    def __init__(self, vocab_size, emb=64, hidden=256):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb)
        self.W_e = nn.Linear(emb, hidden, bias=True)
        self.W_h = nn.Linear(hidden, hidden, bias=False)
        self.U = nn.Linear(hidden, vocab_size)

    def forward(self, x, h=None):                 # x: (B, L)
        B, L = x.shape
        if h is None:
            h = x.new_zeros(B, self.W_h.in_features, dtype=torch.float)
        logits = []
        for t in range(L):                          # 依序展開（無法平行）
            h = torch.tanh(self.W_e(self.embed(x[:, t])) + self.W_h(h))
            logits.append(self.U(h))
        return torch.stack(logits, 1), h           # (B, L, V), (B, H)

# 訓練（teacher forcing + truncated BPTT）
model = CharRNN(vocab_size=V)
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
h = None
for x, y in loader:                  # y 為 x 往右平移一格
    logits, h = model(x, h)
    h = h.detach()                   # 截斷 BPTT：保留值、切斷梯度
    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 梯度裁剪（第 06 章）
    opt.step()

# 生成
@torch.no_grad()
def sample(model, start_ids, n, temperature=1.0):
    x = torch.tensor([start_ids]); h = None; out = list(start_ids)
    logits, h = model(x, h)
    for _ in range(n):
        p = F.softmax(logits[:, -1] / temperature, -1)
        nxt = torch.multinomial(p, 1)
        out.append(nxt.item())
        logits, h = model(nxt, h)
    return out
```

PyTorch 內建 `nn.RNN` 以 cuDNN 實作，速度快很多，但自己寫一次迴圈能幫助理解。

---

## 重點整理

- 語言模型 = 預測下一個詞的機率分布；可為任何文字指派機率
- N-gram：馬可夫假設 + 計數；問題是稀疏與儲存， $n$ 不能太大
- 固定視窗神經 LM：解決稀疏，但視窗太小、權重不共享
- RNN：同一組權重反覆使用，可處理任意長度；缺點是循環計算慢、長距離資訊難以傳遞
- 訓練：teacher forcing + 每步交叉熵；BPTT 中重複權重的梯度 = 各步梯度相加
- Perplexity = exp(平均交叉熵)

## 自我檢測

1. 為什麼增加 n-gram 的 $n$ 會讓稀疏性問題更嚴重？
2. 固定視窗神經 LM 的「不對稱」問題是什麼？RNN 如何解決？
3. 推導：為何重複使用的權重矩陣，其梯度是每個時間步梯度的總和？
4. Teacher forcing 會造成什麼問題？有什麼緩解方法？
5. 一個 RNN LM 的測試集 perplexity 為 100，代表什麼意思？

<details>
<summary>參考答案</summary>

1. 可能的 n-gram 數量為 $|V|^n$，呈指數增長；語料固定時，絕大多數長 n-gram 從未出現，分子或分母為 0 的情況激增。
2. 視窗中不同位置的詞乘上 $W$ 中不同的權重區塊，學到「第 1 個位置的 cat」的知識無法轉移到「第 3 個位置的 cat」。RNN 每步使用相同的 $W_e$、 $W_h$。
3. 把 $W_h$ 視為每一步各有一份複本 $W_h^{(i)}$，但都等於 $W_h$。多變數鏈鎖律： $\frac{\partial J}{\partial W_h} = \sum_i \frac{\partial J}{\partial W_h^{(i)}}\frac{\partial W_h^{(i)}}{\partial W_h} = \sum_i \frac{\partial J}{\partial W_h^{(i)}}$。
4. 曝光偏差：訓練時只見過真實前綴，推論時遇到自己的錯誤會不知所措、錯誤累積。緩解：scheduled sampling、序列級訓練（如 RL）、更大的模型與資料。
5. 平均而言，模型在每一步的不確定性相當於在 100 個詞中均勻猜測。

</details>

## 延伸閱讀

- Jurafsky & Martin Ch. 3：N-gram Language Models
- Karpathy (2015). *The Unreasonable Effectiveness of Recurrent Neural Networks*
- Bengio et al. (2003). *A Neural Probabilistic Language Model*
- Mikolov et al. (2010). *Recurrent neural network based language model*
