# 06 LSTM、Seq2Seq、機器翻譯與注意力機制

> 對應講次：W25 Lecture 6「Advanced Variants of RNNs, Attention」；W26 Lecture 4 後半
> 核心論文：Bengio et al. (1994) *Learning long-term dependencies with gradient descent is difficult*；Pascanu et al. (2013) *On the difficulty of training RNNs*；Hochreiter & Schmidhuber (1997) LSTM；Sutskever et al. (2014) *Sequence to Sequence Learning*；Bahdanau et al. (2015) *Neural Machine Translation by Jointly Learning to Align and Translate*；Luong et al. (2015) *Effective Approaches to Attention-based NMT*

## 學習目標

- **數學上**理解 RNN 為何會梯度消失 / 爆炸
- 掌握 LSTM、GRU 的方程式與「為什麼能緩解梯度消失」
- 理解雙向、多層 RNN
- 理解神經機器翻譯（NMT）、Seq2Seq 架構、beam search、BLEU
- **完整掌握注意力機制**——這是通往 Transformer 的橋樑

---

## 1. 梯度消失與梯度爆炸

### 1.1 直覺

BPTT 時， $\partial J^{(t)}/\partial h^{(1)}$ 要經過連乘：

$$
\frac{\partial J^{(t)}}{\partial h^{(1)}} = \frac{\partial J^{(t)}}{\partial h^{(t)}} \prod_{k=2}^{t}\frac{\partial h^{(k)}}{\partial h^{(k-1)}}
$$

若每個因子都「小於 1」，連乘後趨近 0（**消失**）；若「大於 1」，則趨近無窮（**爆炸**）。

### 1.2 嚴謹一點的推導

設 $h^{(t)} = \sigma(W_h h^{(t-1)} + W_x x^{(t)} + b)$，則

$$
\frac{\partial h^{(t)}}{\partial h^{(t-1)}} = \text{diag}\left(\sigma'(\cdot)\right) W_h
$$

先忽略非線性（ $\sigma$ 為恆等函數），則

$$
\frac{\partial J^{(i)}}{\partial h^{(j)}} = \frac{\partial J^{(i)}}{\partial h^{(i)}} W_h^{\thinspace\ell}, \quad \ell = i - j
$$

將 $W_h$ 做特徵分解， $W_h = \sum_k \lambda_k q_k q_k^\top$（假設可對角化且特徵向量正交）。若所有 $|\lambda_k| \lt  1$， $W_h^{\ell}$ 隨 $\ell$ **指數衰減** → 梯度消失。

加入非線性後，Pascanu et al. (2013) 證明：若 $W_h$ 的最大奇異值 $\lt  1/\gamma$（ $\gamma$ 為 $|\sigma'|$ 的上界，sigmoid 為 1/4、tanh 為 1），則梯度會消失；反之則可能爆炸。

### 1.3 為什麼梯度消失是問題？

**遠處的梯度訊號比近處小很多**，模型只會根據近處的效應更新權重 → **學不到長距離依存（long-term dependency）**。

例：
> When she tried to print her **tickets**, she found that the printer was out of toner. She went to the stationery store to buy more toner. It was very overpriced. After installing the toner into the printer, she finally printed her ___

模型需要記住 7 句之前的 "tickets"。

另一個例子（主謂一致）：
> The **writer** of the books **is**/are ...

語法上正確的是 "is"（主語是 writer），但近處的 "books" 會誤導模型選 "are"——RNN LM 傾向學到**序列近鄰**（sequential recency）而非**句法近鄰（syntactic recency）**。

### 1.4 梯度爆炸與梯度裁剪

梯度爆炸 → SGD 一步走太遠 → 損失變成 Inf/NaN。

**梯度裁剪（Gradient Clipping）**：若梯度範數超過閾值，就等比例縮小：

$$
\text{if } \Vert g\Vert \gt  \text{threshold}: \quad g \leftarrow \frac{\text{threshold}}{\Vert g\Vert}\thinspace g
$$

**方向不變，只縮小步伐。** PyTorch：`torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)`。

> 梯度爆炸好處理（裁剪即可），**梯度消失才是真正的難題**——需要改變架構。

---

## 2. LSTM（Long Short-Term Memory）

### 2.1 核心想法

Hochreiter & Schmidhuber (1997) 提出：除了隱藏狀態 $h^{(t)}$，再加一個**細胞狀態（cell state）** $c^{(t)}$ 作為「長期記憶」。透過三個**閘門**（gate）控制資訊的讀、寫、擦除。

### 2.2 方程式

輸入 $x^{(t)}$，上一步 $h^{(t-1)}, c^{(t-1)}$：

$$
\begin{aligned}
f^{(t)} &= \sigma\left(W_f h^{(t-1)} + U_f x^{(t)} + b_f\right) & \text{遺忘閘（forget gate）} \cr
i^{(t)} &= \sigma\left(W_i h^{(t-1)} + U_i x^{(t)} + b_i\right) & \text{輸入閘（input gate）} \cr
o^{(t)} &= \sigma\left(W_o h^{(t-1)} + U_o x^{(t)} + b_o\right) & \text{輸出閘（output gate）} \cr
\tilde{c}^{(t)} &= \tanh\left(W_c h^{(t-1)} + U_c x^{(t)} + b_c\right) & \text{候選新內容} \cr
c^{(t)} &= f^{(t)} \odot c^{(t-1)} + i^{(t)} \odot \tilde{c}^{(t)} & \text{擦除舊的 + 寫入新的} \cr
h^{(t)} &= o^{(t)} \odot \tanh c^{(t)} & \text{讀出部分記憶}
\end{aligned}
$$

| 閘門 | 值域 | 作用 |
|---|---|---|
| $f$ | (0,1) | 每個維度保留多少舊記憶（1 = 全保留） |
| $i$ | (0,1) | 寫入多少新內容 |
| $o$ | (0,1) | 輸出多少記憶到隱藏狀態 |

### 2.3 為什麼 LSTM 能緩解梯度消失？

關鍵在**細胞狀態的加法更新**：

$$
\frac{\partial c^{(t)}}{\partial c^{(t-1)}} = \text{diag}(f^{(t)}) \ (\text{忽略經過閘門的間接路徑})
$$

- 若遺忘閘 $f \approx 1$、輸入閘 $i \approx 0$，資訊可以**原封不動地傳遞很多步**——形成一條「梯度高速公路」
- 普通 RNN 很難學到一個能在多步間保留資訊的 $W_h$
- 實務上 LSTM 能記住約 100 步，普通 RNN 約 7 步

> ⚠️ LSTM **不保證**沒有梯度消失/爆炸，但提供了讓模型更容易學習長距離依存的路徑。
> 💡 實務技巧：把遺忘閘偏差 $b_f$ 初始化為 1 或 2，讓模型一開始傾向「記住」。

### 2.4 這個想法的推廣：殘差連接

「加法路徑讓梯度直通」的想法不限於 RNN：
- **ResNet** 的殘差連接（skip connection）： $h^{(l+1)} = h^{(l)} + F(h^{(l)})$
- **DenseNet**：每層連接到之後所有層
- **Highway Network**：用閘門控制的殘差連接（受 LSTM 啟發）
- **Transformer** 中的每個子層都有殘差連接（第 07 章）

---

## 3. GRU（Gated Recurrent Unit）

Cho et al. (2014) 提出的簡化版，沒有獨立的細胞狀態：

$$
\begin{aligned}
u^{(t)} &= \sigma\left(W_u h^{(t-1)} + U_u x^{(t)} + b_u\right) & \text{更新閘（update gate）} \cr
r^{(t)} &= \sigma\left(W_r h^{(t-1)} + U_r x^{(t)} + b_r\right) & \text{重置閘（reset gate）} \cr
\tilde{h}^{(t)} &= \tanh\left(W_h (r^{(t)} \odot h^{(t-1)}) + U_h x^{(t)} + b_h\right) \cr
h^{(t)} &= (1 - u^{(t)}) \odot h^{(t-1)} + u^{(t)} \odot \tilde{h}^{(t)}
\end{aligned}
$$

**LSTM vs GRU**：GRU 參數少、算得快；LSTM 是較好的預設選擇（尤其資料多或依存很長時）。兩者表現通常相近。

---

## 4. 雙向與多層 RNN

### 4.1 雙向 RNN（Bidirectional RNN）

情感分析例：「the movie was **terribly** exciting!」——"terribly" 的意義取決於右邊的 "exciting"。

$$
\begin{aligned}
\overrightarrow{h}^{(t)} &= \text{RNN}_{\text{FW}}(\overrightarrow{h}^{(t-1)}, x^{(t)}) \cr
\overleftarrow{h}^{(t)} &= \text{RNN}_{\text{BW}}(\overleftarrow{h}^{(t+1)}, x^{(t)}) \cr
h^{(t)} &= [\overrightarrow{h}^{(t)}; \overleftarrow{h}^{(t)}]
\end{aligned}
$$

⚠️ **只在能取得完整輸入時使用**。語言模型（預測下一個詞）**不能**用雙向，因為看不到未來。BERT 就是「雙向」這個想法的強大延伸。

### 4.2 多層（Stacked）RNN

把第 $l$ 層的隱藏狀態作為第 $l+1$ 層的輸入：低層學較低階特徵，高層學較高階特徵。
- 高效能的 RNN 通常是多層的（NMT 中 encoder 2–4 層、decoder 4 層最佳；Britz et al. 2017）
- 超過 2–4 層時需要殘差連接或密集連接才好訓練
- Transformer 可輕易疊到 12、24 層甚至上百層

---

## 5. 機器翻譯（Machine Translation, MT）

### 5.1 歷史

| 時期 | 方法 |
|---|---|
| 1950s | 規則式、雙語字典（冷戰時期的俄英翻譯） |
| 1990s–2010s | **統計機器翻譯（SMT）**： $\arg\max_y P(x\mid y)P(y)$，翻譯模型 + 語言模型；需學「對齊（alignment）」；系統極其複雜、大量特徵工程 |
| 2014– | **神經機器翻譯（NMT）**：單一端到端神經網路 |
| 2016 | Google Translate 從 SMT 改為 NMT——SMT 系統由數百位工程師花多年打造，NMT 由少數工程師幾個月就超越 |
| 2017– | Transformer 成為主流（第 07 章） |

### 5.2 SMT 的「對齊」問題

翻譯需要知道源語言與目標語言詞之間的對應關係（alignment），但對齊可能是：
- 一對多、多對一、多對多
- 有的詞沒有對應（spurious words）
- 語序大幅改變

SMT 把對齊當作**隱變數**，用 EM 演算法學。NMT 的注意力機制會自動學到「軟對齊」。

---

## 6. Sequence-to-Sequence（Seq2Seq）

### 6.1 架構

兩個 RNN：
- **編碼器（Encoder）**：讀入源句，產生編碼（最後隱藏狀態）
- **解碼器（Decoder）**：以編碼為初始狀態，作為**條件語言模型**生成目標句

```
Encoder RNN                          Decoder RNN
il  a  m'  entarté   →  h_enc  →  <START>  he  hit  me  with  a  pie
↓   ↓   ↓    ↓                       ↓      ↓    ↓   ↓    ↓    ↓   ↓
                                    he    hit   me  with  a   pie <END>
```

Seq2Seq 直接建模：

$$
P(y \mid x) = P(y_1 \mid x)\thinspace P(y_2 \mid y_1, x) \cdots P(y_T \mid y_1, \dots, y_{T-1}, x)
$$

**應用**：翻譯、摘要、對話、程式碼生成、剖析（把樹線性化）……

### 6.2 訓練

端到端訓練，損失為目標句每個位置的負對數機率平均（teacher forcing）：

$$
J = \frac{1}{T}\sum_{t=1}^{T} -\log P(y_t \mid y_{\lt t}, x)
$$

梯度一路反向傳播到編碼器。

### 6.3 資訊瓶頸（Information Bottleneck）

**整個源句的資訊都要塞進一個固定大小的向量 $h_{\text{enc}}$！** 長句子翻譯品質會明顯下降。👉 解法：注意力機制。

---

## 7. 解碼：Greedy vs Beam Search

### 7.1 Greedy Decoding 的問題

每步取最可能的詞，但**無法回頭修正**：

```
輸入：il a m'entarté（he hit me with a pie）
→ he ___
→ he hit ___
→ he hit a ___   ← 錯了！但已經無法撤銷
```

### 7.2 窮舉搜尋

找使 $P(y\mid x)$ 最大的序列——但 $|V|^T$ 種可能，不可行。

### 7.3 Beam Search

每一步保留 **$k$ 個**（beam size，通常 5–10）分數最高的**部分翻譯（hypothesis）**。分數為對數機率和：

$$
\text{score}(y_1, \dots, y_t) = \log P_{\text{LM}}(y_1, \dots, y_t \mid x) = \sum_{i=1}^{t}\log P_{\text{LM}}(y_i \mid y_1, \dots, y_{i-1}, x)
$$

分數都是負的，越高越好。

**演算法**：
1. 每個 hypothesis 展開 $k$ 個候選 → 共 $k^2$ 個
2. 保留分數最高的 $k$ 個
3. 遇到 `<END>` 的 hypothesis 視為完成，放到一旁
4. 持續直到時間步達上限 $T$，或已收集 $n$ 個完成的 hypothesis

**長度正規化**：長句子分數天生較低（加了更多負數），所以最後用

$$
\frac{1}{t}\sum_{i=1}^{t}\log P_{\text{LM}}(y_i \mid y_{\lt i}, x)
$$

選出最佳結果。

> Beam search **不保證**找到最佳解，但比窮舉有效率得多。

---

## 8. 評估：BLEU

**BLEU（Bilingual Evaluation Understudy，Papineni et al. 2002）**：比較機器翻譯與一或多個人工參考翻譯的 n-gram 重疊程度。

$$
\text{BLEU} = \text{BP} \cdot \exp\left(\sum_{n=1}^{4} w_n \log p_n\right), \quad w_n = \frac{1}{4}
$$

- $p_n$：**修正後的 n-gram 精確率**（每個 n-gram 的計數以其在參考翻譯中出現次數為上限，避免 "the the the the" 拿高分）
- **簡短懲罰（Brevity Penalty）**： $\text{BP} = \min\left(1, \exp\left(1 - \frac{\text{ref\_len}}{\text{cand\_len}}\right)\right)$，避免只輸出很短的高精確率句子

**限制**：一個句子有很多種正確翻譯，好的翻譯也可能因用詞與參考不同而得低分。BLEU 在語料層級有用，單句層級不可靠。

NMT 的進展：2013 年前 SMT 系統 BLEU 約 20；2016 年 NMT 系統約 26+，進步幅度是 SMT 多年累積的數倍。

---

## 9. 注意力機制（Attention）⭐

### 9.1 核心想法

**解碼器的每一步，都直接連到編碼器的所有隱藏狀態，並「聚焦」在源句的特定部分。**

### 9.2 方程式

編碼器隱藏狀態 $h_1, \dots, h_N \in \mathbb{R}^{h}$；解碼器第 $t$ 步隱藏狀態 $s_t \in \mathbb{R}^h$。

1. **注意力分數（attention scores）**：

$$
e^t = [s_t^\top h_1, \dots, s_t^\top h_N] \in \mathbb{R}^{N}
$$

2. **注意力分布（attention distribution）**：

$$
\alpha^t = \text{softmax}(e^t) \in \mathbb{R}^{N}
$$

3. **注意力輸出（context vector）**——編碼器狀態的加權平均：

$$
a_t = \sum_{i=1}^{N}\alpha_i^t h_i \in \mathbb{R}^{h}
$$

4. 串接 $[a_t; s_t] \in \mathbb{R}^{2h}$，接著與無注意力的 Seq2Seq 一樣，計算輸出分布。

### 9.3 注意力的一般定義

> 給定一組**值**（values）向量與一個**查詢**（query）向量，注意力根據查詢計算值的**加權和**。

- 加權和是值中資訊的**選擇性摘要**，查詢決定要聚焦在哪些值上
- 注意力是一種從任意集合（值）中取得**固定大小表示**的方法

在 Seq2Seq 中：每個解碼器狀態是 query，編碼器狀態是 values。

### 9.4 注意力分數的計算方式

| 名稱 | 公式 $e_i$ | 備註 |
|---|---|---|
| 基本內積（dot-product） | $s^\top h_i$ | 要求 $s, h_i$ 同維度 |
| 乘法（multiplicative / bilinear, Luong 2015） | $s^\top W h_i$ | $W$ 可學習；參數 $d_1 \times d_2$ |
| 降秩乘法（reduced-rank） | $s^\top (U^\top V) h_i = (Us)^\top(Vh_i)$ | $U, V$ 為低秩矩陣——**這就是 Transformer 的 Q/K 投影！** |
| 加法（additive, Bahdanau 2015） | $v^\top \tanh(W_1 h_i + W_2 s)$ | 兩層小網路 |
| 縮放內積（scaled dot-product） | $\frac{q^\top k_i}{\sqrt{d}}$ | Transformer 使用（第 07 章） |

### 9.5 注意力的好處

1. **大幅提升 NMT 表現**：讓解碼器聚焦於源句相關部分
2. **解決資訊瓶頸**：解碼器可以直接看到整個源句
3. **緩解梯度消失**：提供到遠處狀態的「捷徑」
4. **提供可解釋性**：檢視注意力分布即可看出解碼器在看哪裡
5. **免費得到（軟）對齊**：沒有明確訓練對齊，網路自己學會了！

---

## 10. 作業導讀：A3（W25 版）NMT 架構

W25 的 A3 要求實作 Cherokee/Chinese→English 等語言對的 NMT（不同年份語言對不同；Subword 以 SentencePiece 切分）。典型架構：

- **Encoder**：雙向 LSTM。初始解碼器狀態由編碼器最後的前後向狀態串接後經線性投影： $h_0^{\text{dec}} = W_h[\overleftarrow{h_1^{\text{enc}}}; \overrightarrow{h_m^{\text{enc}}}]$、 $c_0^{\text{dec}}$ 同理
- **Decoder**：LSTMCell，每步輸入 $\bar{y}_ t = [y_t; o_{t-1}]$（詞向量串接上一步的 combined output，稱為 **input feeding**）
- **Attention**：乘法注意力 $e_{t,i} = (h_t^{\text{dec}})^\top W_{\text{attProj}} h_i^{\text{enc}}$
- **Combined output**： $u_t = [a_t; h_t^{\text{dec}}]$， $v_t = W_u u_t$， $o_t = \text{dropout}(\tanh(v_t))$， $P_t = \text{softmax}(W_{\text{vocab}} o_t)$
- **Masking**：padding 位置的注意力分數設為 $-\infty$，避免注意到 `<pad>`

```python
# 注意力 + masking 的核心
e_t = torch.bmm(enc_hiddens_proj, dec_hidden.unsqueeze(2)).squeeze(2)   # (B, src_len)
e_t = e_t.masked_fill(enc_masks.bool(), -float('inf'))                   # pad 位置
alpha_t = F.softmax(e_t, dim=1)                                          # (B, src_len)
a_t = torch.bmm(alpha_t.unsqueeze(1), enc_hiddens).squeeze(1)            # (B, 2h)
```

---

## 重點整理

- RNN 梯度涉及 $W_h$ 的連乘：最大奇異值小 → 消失，大 → 爆炸
- 梯度爆炸 → **梯度裁剪**；梯度消失 → **改架構**（LSTM/GRU、殘差連接）
- LSTM 的細胞狀態以**加法**更新，遺忘閘 ≈ 1 時資訊與梯度可長距離傳遞
- 雙向 RNN 需要完整輸入；多層 RNN 學習階層特徵
- Seq2Seq = 編碼器 + 條件語言模型解碼器；問題是**資訊瓶頸**
- Beam search 保留 $k$ 個候選，需長度正規化
- BLEU：修正 n-gram 精確率的幾何平均 × 簡短懲罰
- **注意力 = 用 query 對 values 做加權平均**；解決瓶頸、緩解梯度消失、提供可解釋性

## 自我檢測

1. 為什麼梯度爆炸可以用裁剪解決，梯度消失卻不行？
2. 寫出 LSTM 細胞狀態的更新式，並解釋為何它有助於長距離依存。
3. 雙向 RNN 能用於語言模型嗎？為什麼？
4. Beam search 中為何需要長度正規化？
5. 若注意力分數使用 $s^\top W h_i$， $s \in \mathbb{R}^{d_1}$， $h_i \in \mathbb{R}^{d_2}$， $W$ 的形狀為何？為什麼降秩版本更有效率？
6. BLEU 為何需要「修正的」n-gram 精確率與簡短懲罰？

<details>
<summary>參考答案</summary>

1. 爆炸是「步伐太大」，縮小步伐即可保留方向；消失是「遠處訊號本身已經不見了」，無論怎麼縮放都救不回，只能改變資訊/梯度的傳遞路徑。
2. $c^{(t)} = f^{(t)}\odot c^{(t-1)} + i^{(t)}\odot\tilde{c}^{(t)}$。加法結構讓 $\partial c^{(t)}/\partial c^{(t-1)} \approx \text{diag}(f^{(t)})$，當 $f\approx 1$ 時梯度幾乎不衰減。
3. 不行。語言模型預測下一個詞時不能看到未來的詞，否則等於偷看答案。
4. 每多一個詞就加上一個負的對數機率，長句分數必然較低，不正規化會偏好過短的翻譯。
5. $W \in \mathbb{R}^{d_1\times d_2}$；降秩版本 $U \in \mathbb{R}^{k\times d_1}$、 $V\in\mathbb{R}^{k\times d_2}$， $k \ll d_1, d_2$，參數量與計算量從 $d_1 d_2$ 降到 $k(d_1 + d_2)$。
6. 不修正的話，重複輸出常見詞（如 "the the the"）可得到滿分精確率；不加簡短懲罰的話，只輸出少數有把握的詞即可得到高精確率。

</details>

## 延伸閱讀

- Olah (2015). *Understanding LSTM Networks*（colah's blog，圖解經典）
- Bahdanau, Cho & Bengio (2015). *NMT by Jointly Learning to Align and Translate*
- Luong, Pham & Manning (2015). *Effective Approaches to Attention-based NMT*
- Britz et al. (2017). *Massive Exploration of Neural Machine Translation Architectures*
- Vanishing Gradients Jupyter Notebook（CS224N 課程網頁 readings）
