# 10 高效適配：Prompting 與參數高效微調（PEFT）

> 對應講次：W25 Lecture 11、W26 Lecture 9「Efficient Adaptation (Prompting + PEFT)」；W26 客座「Tinker and LoRA Without Regret」（John Schulman）
> 核心論文：Brown et al. (2020) GPT-3；Wei et al. (2022) *Chain-of-Thought Prompting*；Frankle & Carbin (2019) *The Lottery Ticket Hypothesis*；Houlsby et al. (2019) *Parameter-Efficient Transfer Learning for NLP*；Hu et al. (2022) *LoRA*；Dettmers et al. (2023) *QLoRA*

## 學習目標

- 掌握零樣本、少樣本提示與 in-context learning 的特性與限制
- 理解 Chain-of-Thought 提示為何有效
- 理解為何需要參數高效微調，以及「稀疏子網路」（彩票假說）的想法
- **掌握 LoRA 的數學、初始化、合併與超參數**
- 比較 Adapter、Prefix tuning、Prompt tuning、LoRA、QLoRA

---

## 1. 適配大型模型的光譜

```
不更新參數 ←───────────────────────────────────────────→ 更新全部參數
Zero-shot  Few-shot   Prompt     Prefix    Adapter   LoRA    全參數微調
prompting  (ICL)      tuning     tuning
```

越往右，適配能力越強，但成本越高（計算、儲存、資料需求）。

---

## 2. Prompting

### 2.1 Zero-shot 與 Few-shot

- **Zero-shot**：只給任務描述
  ```
  Q: 台灣最高的山是哪座？
  A:
  ```
- **Few-shot / In-context learning（ICL）**：在提示中放入 $k$ 個示範
  ```
  評論：這家餐廳的牛肉麵超好吃！→ 正面
  評論：服務生態度很差，等了一個小時。→ 負面
  評論：價格合理，環境乾淨。→
  ```

GPT-3 論文發現：ICL 能力隨模型規模提升，且 few-shot > one-shot > zero-shot。

### 2.2 ICL 的有趣性質

- **對示範的格式非常敏感**：示範的順序、標籤用詞、範例選擇都會大幅影響表現（Zhao et al. 2021 *Calibrate Before Use*）
- **標籤正確性沒有想像中重要**：Min et al. (2022) 發現把示範中的標籤隨機打亂，表現只稍微下降——示範主要提供**輸入分布、標籤空間與格式**的資訊
- 但對夠大的模型，**翻轉標籤**會讓模型跟著翻轉（大模型能真正從上下文學習映射）
- 理論觀點：ICL 可視為在前向傳播中隱式執行梯度下降 / 貝氏推論

### 2.3 Chain-of-Thought（CoT）提示

Wei et al. (2022)：在示範中加入**逐步推理過程**：

```
Q: Roger 有 5 顆網球。他又買了 2 罐網球，每罐 3 顆。他現在有幾顆？
A: Roger 原本有 5 顆。2 罐各 3 顆共 6 顆。5 + 6 = 11。答案是 11。

Q: 餐廳有 23 顆蘋果，用掉 20 顆做午餐，又買了 6 顆。現在有幾顆？
A:
```

- 在數學應用題（GSM8K）上大幅提升，且**只有夠大的模型才有效**（湧現能力）
- **Zero-shot CoT**（Kojima et al. 2022）：只要在提示末加上「**Let's think step by step.**」就有效！
- 為什麼有效？讓模型「用更多的 token（更多計算）」來解決問題，並把複雜問題分解成中間步驟

詳細的推理技術見第 13 章。

### 2.4 Prompting 的限制

- 上下文長度有限，能放的示範數量有限
- 對複雜任務，提示的效果有天花板
- 每次推論都要處理長提示 → 成本高
- 提示工程很脆弱、難以系統化

---

## 3. 為什麼需要參數高效微調？

全參數微調一個 70B 模型：
- **計算**：需要多張 GPU，記憶體約 1TB 以上（參數 + 梯度 + Adam 狀態）
- **儲存**：每個任務一份 140GB 的副本（bf16），100 個任務 = 14TB
- **災難性遺忘**：可能損害預訓練學到的通用能力

**PEFT 目標**：只訓練很少的參數（通常 < 1%），達到接近全參數微調的效果。

### 3.1 彩票假說（The Lottery Ticket Hypothesis）

Frankle & Carbin (2019)：

> 一個隨機初始化的稠密網路中，存在一個**子網路（中獎彩券）**，若單獨以**相同的初始值**訓練，能在相近的迭代次數內達到與原網路相當的準確率。

做法（迭代剪枝）：
1. 隨機初始化 $\theta_0$，訓練得到 $\theta_j$
2. 剪掉 $p$% 數值最小的權重，得到遮罩 $m$
3. 把剩下的權重**重設回 $\theta_0$**，重新訓練 $m \odot \theta_0$
4. 重複

啟示：**神經網路有大量冗餘，真正需要的參數可能很少。** 這啟發了「只更新少量參數就能適配」的想法——而且在預訓練模型上，下游任務的適配似乎存在於一個**低維子空間**中（Aghajanyan et al. 2021 *Intrinsic Dimensionality*）。

---

## 4. PEFT 方法

### 4.1 Adapter（Houlsby et al. 2019）

在每個 Transformer 子層後插入小型瓶頸網路：

$$
\text{Adapter}(h) = h + W_{\text{up}}\thinspace\text{ReLU}(W_{\text{down}} h), \quad W_{\text{down}}\in\mathbb{R}^{r\times d},\  W_{\text{up}}\in\mathbb{R}^{d\times r},\  r \ll d
$$

- 只訓練 adapter（及 LayerNorm），凍結原模型
- 以約 3.6% 的參數達到全參數微調 0.4% 以內的 GLUE 表現
- 缺點：**增加推論延遲**（多了串連的層，無法合併）

### 4.2 Prefix Tuning（Li & Liang 2021）與 Prompt Tuning（Lester et al. 2021）

- **Prompt tuning**：在輸入嵌入前加上 $k$ 個**可學習的連續向量**（soft prompt），只訓練這些向量
  - 模型越大效果越好，在 11B 規模時接近全參數微調
- **Prefix tuning**：在**每一層**的 keys 與 values 前加上可學習的前綴向量
- 優點：參數極少（0.01%–0.1%）；同一個 batch 中可混合不同任務
- 缺點：佔用上下文長度；較難優化；小模型上效果較差

### 4.3 LoRA（Low-Rank Adaptation，Hu et al. 2022）⭐

#### 核心假設

微調時的權重**更新量** $\Delta W$ 是**低秩**的。

#### 方法

對預訓練權重 $W_0 \in \mathbb{R}^{d\times k}$，凍結 $W_0$，把更新量參數化為兩個小矩陣的乘積：

$$
\boxed{W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}BA}, \qquad B\in\mathbb{R}^{d\times r},\  A\in\mathbb{R}^{r\times k},\  r \ll \min(d, k)
$$

前向計算：

$$
h = W_0 x + \frac{\alpha}{r}BAx
$$

```
        x ──┬──────→ [W₀ (凍結)] ─────────┐
            │                             (+) → h
            └──→ [A (r×k)] → [B (d×r)] ─×α/r┘
                  隨機初始化     初始化為 0
```

#### 關鍵細節

1. **初始化**： $A \sim \mathcal{N}(0, \sigma^2)$，**$B = 0$** → 訓練開始時 $\Delta W = 0$，模型行為與預訓練模型完全相同
2. **縮放因子 $\alpha / r$**：讓改變 $r$ 時不需要重新調學習率；常見設定 $\alpha = 2r$ 或 $\alpha = 16$
3. **參數量**： $r(d + k)$ vs 原本 $dk$。例如 $d = k = 4096$、 $r = 8$： $65{,}536$ vs $16{,}777{,}216$，**只有 0.39%**
4. **套用在哪些層？** 原論文只用在 attention 的 $W_q, W_v$；後續研究發現**套用在所有線性層（包含 MLP）效果更好**
5. **零推論延遲**：部署時可把 $BA$ **合併**回 $W_0$： $W = W_0 + \frac{\alpha}{r}BA$，與原模型結構完全相同
6. **任務切換**：只需儲存/交換小小的 $A, B$（幾 MB）；可同時服務多個 LoRA（如 S-LoRA、Punica）

#### 為什麼低秩就夠？

原論文的實驗：GPT-3 175B 上， $r = 1$ 或 $2$ 就已經有不錯表現； $\Delta W$ 與 $W_0$ 的頂部奇異方向相關但**放大了 $W_0$ 中未被強調的方向**——微調是在「放大預訓練中已存在但不突出的特徵」。

#### 程式碼

```python
import math, torch, torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False                     # 凍結原權重
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # B = 0
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.drop(x) @ self.A.T @ self.B.T * self.scale

    @torch.no_grad()
    def merge(self):                                    # 部署前合併
        self.base.weight += (self.B @ self.A) * self.scale
        return self.base
```

實務上使用 Hugging Face `peft`：

```python
from peft import LoraConfig, get_peft_model
config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"],
                    task_type="CAUSAL_LM")
model = get_peft_model(model, config)
model.print_trainable_parameters()   # 例：trainable params: 40M || all params: 8B || 0.5%
```

### 4.4 QLoRA（Dettmers et al. 2023）

讓 **65B 模型能在單張 48GB GPU 上微調**：
1. **4-bit NormalFloat（NF4）量化**凍結的基礎模型：資訊理論上對常態分布權重最佳的 4-bit 資料型別
2. **雙重量化（Double Quantization）**：連量化常數也量化，進一步省記憶體
3. **分頁優化器（Paged Optimizers）**：用 NVIDIA 統一記憶體處理記憶體峰值
4. LoRA 權重維持 bf16 計算；前向時把 NF4 權重反量化成 bf16

Guanaco（QLoRA 訓練的模型）在 Vicuna benchmark 上達到 ChatGPT 99.3% 的表現。

### 4.5 「LoRA Without Regret」（W26 客座 John Schulman；Thinking Machines 2025 部落格文章）

系統性比較 LoRA 與全參數微調的結論重點（依該文章摘要）：
- 在中小型 SFT 資料集與**強化學習**上，LoRA 可以**完全追平**全參數微調
- 關鍵：**套用在所有層，特別是 MLP**；只套用在 attention 會明顯較差
- LoRA 的最佳學習率約為全參數微調的 **10 倍**
- 資料量超過 LoRA 容量時（大規模 SFT）才會落後
- **RL 每個 episode 提供的資訊量很少**，即使 rank 1 也足夠
- 對大 batch size 的容忍度較低

Tinker 是 Thinking Machines 推出的微調 API，讓研究者以 LoRA 方式微調開源模型，而不必自己管理分散式訓練基礎設施。

### 4.6 方法比較

| 方法 | 可訓練參數 | 推論額外延遲 | 佔用上下文 | 可合併 | 備註 |
|---|---|---|---|---|---|
| 全參數微調 | 100% | 無 | 否 | — | 最強但最貴 |
| Adapter | 0.5–5% | **有** | 否 | 否 | 早期主流 |
| Prefix tuning | 0.1% | 輕微 | **是** | 否 | 不易優化 |
| Prompt tuning | 0.01% | 輕微 | **是** | 否 | 需大模型 |
| BitFit | 0.1%（只訓練 bias） | 無 | 否 | 是 | 簡單基準線 |
| **LoRA** | 0.1–1% | **無**（合併後） | 否 | **是** | **目前最常用** |
| QLoRA | 同 LoRA | 量化/反量化開銷 | 否 | 需小心 | 極省記憶體 |

---

## 重點整理

- 適配光譜：zero-shot → few-shot ICL → soft prompt → adapter → LoRA → 全參數微調
- ICL 對格式敏感；示範主要提供格式與分布資訊；CoT 讓模型逐步推理，大模型才有效
- 彩票假說：網路中存在可單獨訓練的稀疏子網路 → 適配可能只需低維子空間
- **LoRA**： $W = W_0 + \frac{\alpha}{r}BA$， $B$ 初始化為 0，可合併、零推論延遲
- QLoRA：4-bit NF4 基礎模型 + LoRA，單卡微調大模型
- LoRA 套用到所有層（含 MLP）、學習率較大時可接近全參數微調

## 自我檢測

1. 為什麼 LoRA 的 $B$ 要初始化為 0，而不是 $A$ 和 $B$ 都隨機？
2. 對 $d = k = 8192$、 $r = 16$ 的線性層，LoRA 的參數量是原本的幾 %？
3. 為什麼 LoRA 推論時沒有額外延遲，而 Adapter 有？
4. Prompt tuning 與 Prefix tuning 的差別是什麼？
5. 為何 zero-shot CoT（"Let's think step by step"）有效？
6. 若要在一個 24GB GPU 上微調 13B 模型，你會選什麼方法？為什麼？

<details>
<summary>參考答案</summary>

1. 確保訓練開始時 $\Delta W = BA = 0$，模型與預訓練模型完全相同，不會一開始就破壞預訓練的知識；若兩者都隨機，初始的 $\Delta W$ 是隨機雜訊。（不能兩者都為 0，否則梯度永遠為 0。）
2. $r(d+k)/(dk) = 16 \times 16384 / 8192^2 \approx 0.39$%。
3. LoRA 的更新是線性的，可以直接加回 $W_0$ 得到同樣大小的權重矩陣；Adapter 中有非線性（ReLU），是串接的額外層，無法合併。
4. Prompt tuning 只在輸入嵌入層前加可學習向量；Prefix tuning 在每一層的 K/V 前都加，影響更直接、參數更多。
5. 引導模型產生中間推理步驟，等於給模型更多計算（更多 token）來處理問題，並模仿預訓練資料中「逐步解題」的文本分布。
6. QLoRA：13B 模型在 bf16 需要 26GB 光是權重就放不下；4-bit 量化後約 7GB，加上 LoRA 參數、優化器狀態與激活值可放進 24GB。

</details>

## 延伸閱讀

- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*
- Lialin et al. (2023). *Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning*
- Thinking Machines (2025). *LoRA Without Regret*（部落格）
- Hugging Face PEFT 文件
