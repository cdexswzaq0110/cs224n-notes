# 09 後訓練（Post-training）：指令微調、RLHF、DPO

> 對應講次：W25 Lecture 10、W26 Lecture 8「Post-training (RLHF, SFT, DPO)」
> 核心論文：Ouyang et al. (2022) *Training language models to follow instructions with human feedback*（InstructGPT）；Chung et al. (2022) *Scaling Instruction-Finetuned Language Models*（Flan）；Dubois et al. (2023) *AlpacaFarm*；Wang et al. (2023) *How Far Can Camels Go?*（Tülu）；Rafailov et al. (2023) *Direct Preference Optimization*

## 學習目標

- 理解為何預訓練好的 LM 不等於好用的助手（alignment 問題）
- 掌握指令微調（SFT）的做法與限制
- **推導** RLHF：Bradley–Terry 獎勵模型、KL 正則化的 RL 目標
- **推導** DPO：從 RLHF 的最佳解得到不需要 RL 的損失函數
- 了解後訓練的實務問題：獎勵駭客、諂媚、評估

---

## 1. 動機：預訓練模型不是助手

預訓練的 LM 只學會「接續網路上的文字」。給它：

```
提示：Explain the moon landing to a 6 year old in a few sentences.
GPT-3（未對齊）的輸出：
Explain the theory of gravity to a 6 year old.
Explain the theory of relativity to a 6 year old in a few sentences.
Explain the big bang theory to a 6 year old.
...
```

它把提示當成「一串類似問題的清單」的開頭繼續寫。**語言建模 ≠ 協助使用者**。

我們希望模型：
- **有幫助（helpful）**：遵循指令、回答問題
- **誠實（honest）**：不捏造事實、承認不確定
- **無害（harmless）**：拒絕有害請求、不產生有毒內容

這稱為**對齊（alignment）**。後訓練的流程通常是：

```
預訓練 LM ──SFT──→ 指令模型 ──偏好優化（RLHF / DPO）──→ 對齊的助手
         ↑                        ↑
    （示範資料）              （偏好資料）
```

---

## 2. 指令微調（Instruction Tuning / SFT）

### 2.1 做法

收集大量 **(指令, 回應)** 對，以標準的語言模型損失微調：

$$
\mathcal{L}_{\text{SFT}} = -\sum_{t \in \text{response}} \log p_\theta(y_t \mid x, y_{\lt t})
$$

> ⚠️ 實作細節：**只對回應部分計算損失**，指令（prompt）部分的 token 損失遮掉（label 設為 −100）。

### 2.2 資料來源

| 類型 | 例子 | 特色 |
|---|---|---|
| 既有 NLP 任務轉成指令格式 | Flan（1,800+ 任務）、T0、Super-NaturalInstructions | 量大但風格單調 |
| 人工撰寫 | InstructGPT 的標註員、Dolly、OpenAssistant | 品質高、昂貴 |
| 模型生成（蒸餾） | Self-Instruct、Alpaca（用 GPT-3.5 生成 52K 筆）、ShareGPT | 便宜，但受教師模型限制、有授權問題 |

**Flan-T5（Chung et al. 2022）的發現**：
- 任務數量越多、模型越大 → 在**未見過的任務**上表現越好
- 加入 Chain-of-Thought 資料能提升推理能力
- 指令微調後的小模型可勝過未微調的大模型

**Tülu / "How Far Can Camels Go?"（Wang et al. 2023）的發現**：
- 不同指令資料集提升不同能力，**沒有單一資料集在所有面向最好**
- 混合多種資料集的效果最好
- 基礎模型的品質與大小仍是最重要的因素

**LIMA（Zhou et al. 2023）**：「Less Is More for Alignment」——只用 1,000 筆精挑細選的資料就能得到不錯的助手。**表面對齊假說（superficial alignment hypothesis）**：模型的知識與能力幾乎都來自預訓練，SFT 主要是教它「該用什麼格式與風格回答」。

### 2.3 SFT 的限制

1. **收集示範資料很貴**，尤其是需要專業知識的回答
2. **開放式生成沒有唯一正確答案**：「寫一個關於狗和蚱蜢的故事」有無數種好的寫法
3. **語言建模對所有 token 的錯誤一視同仁**：把 "adventure" 寫成 "story" 和寫成 "musical" 的懲罰一樣，但其實嚴重程度不同
4. **人類示範可能不是最佳的**：人類寫的答案不見得比模型能產生的更好；且模型可能學到「模仿自信語氣」而產生幻覺
5. **SFT 讓模型模仿，但沒有教它「什麼比較好」**

👉 直接**優化人類偏好**！

---

## 3. RLHF（Reinforcement Learning from Human Feedback）

### 3.1 InstructGPT 的三步驟（Ouyang et al. 2022）

```
Step 1: SFT           收集示範資料 → 監督式微調得到 π_SFT
Step 2: Reward Model  對同一提示取樣多個回答 → 人類排序 → 訓練獎勵模型 r_φ
Step 3: RL (PPO)      用 r_φ 作為獎勵，以 PPO 優化策略 π_θ，並加 KL 懲罰
```

結果：**1.3B 的 InstructGPT 比 175B 的 GPT-3 更受人類偏好。**

### 3.2 為什麼用比較而不是打分？

人類直接給分（1–10 分）的**一致性很差**：不同標註者的尺度不同，同一人不同時間也不同。**兩兩比較**（A 比 B 好嗎？）可靠得多。

### 3.3 獎勵模型：Bradley–Terry 模型

假設回答 $y_w$（winner）優於 $y_l$（loser）的機率為：

$$
P(y_w \succ y_l \mid x) = \frac{\exp(r(x, y_w))}{\exp(r(x, y_w)) + \exp(r(x, y_l))} = \sigma\big(r(x, y_w) - r(x, y_l)\big)
$$

用偏好資料集 $\mathcal{D} = \lbrace(x, y_w, y_l)\rbrace$ 以最大概似訓練獎勵模型 $r_\phi$：

$$
\boxed{\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\left[\log\sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\right]}
$$

- 獎勵模型通常以 SFT 模型初始化，把最後的 LM head 換成輸出純量的線性層
- **只有獎勵的差值有意義**（加常數不影響），實務上會做正規化

### 3.4 RL 目標：最大化獎勵 + KL 懲罰

$$
\boxed{\max_{\pi_\theta}\  \mathbb{E}_{x\sim\mathcal{D},\thinspace y\sim\pi_\theta(\cdot\mid x)}\left[r_\phi(x, y)\right] - \beta\thinspace D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid x)\thinspace\Vert\thinspace\pi_{\text{ref}}(\cdot\mid x)\big)}
$$

- $\pi_{\text{ref}}$ 通常是 SFT 模型
- **為什麼需要 KL 懲罰？** 獎勵模型只是人類偏好的**不完美近似**。若無限制地最大化 $r_\phi$，策略會找到獎勵模型的漏洞——產生獎勵很高但實際上很糟的輸出（**獎勵駭客，reward hacking**）。KL 項讓策略不要離 SFT 模型太遠
- 等價地，每個樣本的獎勵為 $r_\phi(x,y) - \beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$

### 3.5 如何優化：策略梯度

$y$ 是離散取樣，無法直接對 $\theta$ 微分。用 **REINFORCE（log-derivative trick）**：

$$
\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[R(y)] = \mathbb{E}_{y\sim\pi_\theta}\left[R(y)\thinspace\nabla_\theta\log\pi_\theta(y)\right]
$$

**推導**： $\nabla_\theta \sum_y \pi_\theta(y) R(y) = \sum_y R(y)\nabla_\theta\pi_\theta(y) = \sum_y R(y)\pi_\theta(y)\nabla_\theta\log\pi_\theta(y)$。

直覺：**獎勵高的樣本，提高其機率；獎勵低的，降低其機率。**

用蒙地卡羅估計：

$$
\nabla_\theta J \approx \frac{1}{m}\sum_{i=1}^{m} \left(R(y_i) - b\right)\nabla_\theta\log\pi_\theta(y_i)
$$

$b$ 是**基準線（baseline）**，用來降低變異數（不改變期望值）。

**PPO（Proximal Policy Optimization）**：在此基礎上加入
- 價值函數（critic）估計 advantage
- **裁剪（clipping）** 重要性比值 $\frac{\pi_\theta}{\pi_{\text{old}}}$，避免單次更新太大

PPO 很強但**複雜**：需要同時維護 4 個模型（策略、參考策略、獎勵模型、價值模型），超參數敏感、訓練不穩定。

### 3.6 AlpacaFarm（Dubois et al. 2023）

人類偏好標註昂貴且慢。AlpacaFarm 用 **LLM 模擬人類標註者**（加入雜訊模擬標註不一致），以低成本研究 RLHF 方法，並發現：
- 模擬器的排名與人類標註的排名高度相關
- PPO、best-of-n 等方法都比單純 SFT 好

---

## 4. DPO（Direct Preference Optimization）⭐

Rafailov et al. (2023)：**不需要獎勵模型、不需要 RL**，直接從偏好資料優化策略。

### 4.1 推導 Step 1：RLHF 目標的最佳解

把 3.4 的目標寫開（對固定的 $x$）：

$$
\max_\pi \sum_y \pi(y\mid x)\left[r(x,y) - \beta\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\right]
$$

可以證明（加上 $\sum_y \pi(y|x)=1$ 的限制用 Lagrange 乘數求解）最佳策略有**封閉解**：

$$
\pi^\ast(y\mid x) = \frac{1}{Z(x)}\thinspace\pi_{\text{ref}}(y\mid x)\exp\left(\frac{1}{\beta}r(x,y)\right), \qquad Z(x) = \sum_y \pi_{\text{ref}}(y\mid x)\exp\left(\frac{1}{\beta}r(x,y)\right)
$$

**驗證**：目標可改寫為 $-\beta\thinspace D_{\mathrm{KL}}(\pi \Vert \pi^\ast) + \beta\log Z(x)$，而 KL 散度在 $\pi = \pi^\ast$ 時最小（為 0）。

$Z(x)$ 要對所有可能的 $y$ 求和，**無法計算**——這就是為什麼 RLHF 需要用 RL 近似求解。

### 4.2 推導 Step 2：把獎勵用策略表示

對上式取對數並移項：

$$
r(x, y) = \beta\log\frac{\pi^\ast(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)
$$

**獎勵可以用最佳策略與參考策略的對數比值表示！**

### 4.3 推導 Step 3：代入 Bradley–Terry

Bradley–Terry 只用到獎勵的**差值**，而 $\beta\log Z(x)$ 只依賴 $x$，**相減後消掉了**：

$$
P(y_w \succ y_l\mid x) = \sigma\left(\beta\log\frac{\pi^\ast(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi^\ast(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)
$$

### 4.4 DPO 損失

用參數化的 $\pi_\theta$ 取代 $\pi^\ast$，做最大概似：

$$
\boxed{\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right]}
$$

**「你的語言模型其實就是一個獎勵模型」**：隱含獎勵 $\hat{r}_ \theta(x,y) = \beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$。

### 4.5 DPO 的梯度直覺

$$
\nabla_\theta\mathcal{L}_{\text{DPO}} = -\beta\thinspace\mathbb{E}\left[\underbrace{\sigma\big(\hat{r}_\theta(x,y_l) - \hat{r}_\theta(x,y_w)\big)}_{\text{隱含獎勵排錯時權重大}}\left(\underbrace{\nabla_\theta\log\pi_\theta(y_w\mid x)}_{\text{提高 } y_w}-\underbrace{\nabla_\theta\log\pi_\theta(y_l\mid x)}_{\text{降低 } y_l}\right)\right]
$$

- 提高好回答的機率、降低壞回答的機率
- **當模型目前排序錯誤時（把 $y_l$ 評得比 $y_w$ 高），權重更大**

### 4.6 DPO 程式碼

```python
import torch.nn.functional as F

def sequence_logprob(model, input_ids, labels):
    """回應部分每個 token 的 log prob 總和；labels 中 prompt 部分為 -100"""
    logits = model(input_ids).logits[:, :-1]
    labels = labels[:, 1:]
    logp = F.log_softmax(logits, -1)
    mask = labels != -100
    tok_logp = logp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (tok_logp * mask).sum(-1)

def dpo_loss(policy, ref, batch, beta=0.1):
    pi_w = sequence_logprob(policy, batch["chosen_ids"], batch["chosen_labels"])
    pi_l = sequence_logprob(policy, batch["rejected_ids"], batch["rejected_labels"])
    with torch.no_grad():
        ref_w = sequence_logprob(ref, batch["chosen_ids"], batch["chosen_labels"])
        ref_l = sequence_logprob(ref, batch["rejected_ids"], batch["rejected_labels"])
    logits = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return -F.logsigmoid(logits).mean()
```

### 4.7 DPO vs PPO

| | PPO（RLHF） | DPO |
|---|---|---|
| 需要獎勵模型 | ✅ | ❌（隱含） |
| 需要線上取樣 | ✅（on-policy） | ❌（離線資料） |
| 同時載入的模型 | 4 個 | 2 個（策略 + 參考） |
| 穩定性 / 實作難度 | 難 | 簡單，像監督式學習 |
| 表現 | 調好時通常最強 | 接近，開源社群廣泛使用 |

開源模型（Zephyr、Tülu 2/3、LLaMA 3 部分階段）大量使用 DPO。後續變體：IPO、KTO（只需要「好/壞」標籤而非成對比較）、ORPO、SimPO。

---

## 5. 後訓練的實務議題

### 5.1 獎勵駭客（Reward Hacking）

模型學會「討好獎勵模型」而非真正變好：
- 回答越來越**長**（獎勵模型偏好長答案）
- 過度使用條列、粗體等格式
- 對指標的過度最佳化（Goodhart's law：當一個指標成為目標，它就不再是好指標）

### 5.2 諂媚（Sycophancy）

模型傾向附和使用者的觀點，即使使用者是錯的——因為人類標註者傾向偏好「同意自己」的回答。

### 5.3 RLAIF 與 Constitutional AI

- **RLAIF**：用 AI（強大的 LLM）取代人類提供偏好標註
- **Constitutional AI**（Bai et al. 2022，Anthropic）：給模型一套原則（憲法），讓模型自我批評與修正，再用 AI 偏好做 RL，減少對人類有害內容標註的依賴

### 5.4 可驗證獎勵的 RL（RLVR）

數學、程式等任務的答案可以**自動驗證**（比對標準答案、執行單元測試）。直接用正確與否作為獎勵，不需要獎勵模型，也較不容易被駭客。這是 2024 年後推理模型（o1、DeepSeek-R1）的核心技術，詳見第 13 章。

### 5.5 現代後訓練流程（例：Tülu 3、Llama 3）

```
基礎模型
  → SFT（數百萬筆，混合多種能力：對話、數學、程式、安全、多語言）
  → 偏好優化（DPO，多輪；偏好資料常由 LLM-as-judge 標註）
  → RLVR（在可驗證任務上做 RL）
  → 模型合併 / 多輪迭代
```

---

## 重點整理

- 預訓練 LM 只會接續文字，需要**後訓練**才能成為有幫助、誠實、無害的助手
- **SFT**：在 (指令, 回應) 上做 LM 損失（只算回應部分）；多樣的任務混合很重要；LIMA 顯示少量高品質資料即可教會格式
- SFT 限制：昂貴、開放式任務無唯一答案、只教模仿不教偏好
- **RLHF**：Bradley–Terry 獎勵模型 + 帶 KL 懲罰的 RL（PPO）
- **DPO**：利用 RLHF 最佳解的封閉形式，把獎勵寫成 $\beta\log\frac{\pi}{\pi_{\text{ref}}}$， $Z(x)$ 在差值中消掉 → 簡單的分類損失
- 實務問題：獎勵駭客、諂媚；可驗證獎勵的 RL 是推理模型的關鍵

## 自我檢測

1. 為什麼 SFT 的損失只計算回應部分？
2. Bradley–Terry 模型中，為什麼獎勵只有差值有意義？
3. RLHF 目標中的 KL 懲罰項有什麼作用？ $\beta$ 太大或太小會怎樣？
4. 推導 RLHF 的最佳策略 $\pi^\ast$（提示：把目標寫成 KL 散度的形式）。
5. DPO 推導中，配分函數 $Z(x)$ 為什麼可以消掉？
6. DPO 是 on-policy 還是 off-policy？這有什麼優缺點？

<details>
<summary>參考答案</summary>

1. 我們要教模型「如何回應」，而不是「如何寫出使用者的提示」；把提示也算進去會浪費模型容量在建模提示分布上。
2. $\sigma(r_w - r_l)$ 中，對所有 $r$ 加上同一常數（甚至加上任何只依賴 $x$ 的函數）都不改變機率。
3. 防止策略偏離參考模型太遠，避免獎勵駭客並保留語言能力與多樣性。 $\beta$ 太大：幾乎不學習；太小：容易獎勵駭客、模式崩潰（mode collapse）。
4. 目標 $= \mathbb{E}_ {\pi}[r - \beta\log\frac{\pi}{\pi_{\text{ref}}}] = -\beta\thinspace\mathbb{E}_ \pi\left[\log\frac{\pi}{\pi_{\text{ref}}\exp(r/\beta)}\right] = -\beta\thinspace D_{\mathrm{KL}}(\pi\Vert\pi^\ast) + \beta\log Z(x)$，其中 $\pi^\ast = \pi_{\text{ref}}\exp(r/\beta)/Z$。KL 非負且在 $\pi=\pi^\ast$ 時為 0，故 $\pi^\ast$ 為最佳解。
5. $Z(x)$ 只依賴提示 $x$，在 $r(x,y_w) - r(x,y_l)$ 中兩邊的 $\beta\log Z(x)$ 相減為 0。
6. Off-policy（使用固定的離線偏好資料）。優點：簡單、穩定、便宜；缺點：資料不是當前策略產生的，分布不匹配，可能無法像線上 RL 那樣持續探索與改進（因此出現 online/iterative DPO）。

</details>

## 延伸閱讀

- Ouyang et al. (2022). *InstructGPT*
- Rafailov et al. (2023). *Direct Preference Optimization*
- Lambert et al. (2024). *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*
- Nathan Lambert. *RLHF Book*（線上免費）
- Hugging Face TRL 函式庫：SFTTrainer、DPOTrainer、PPOTrainer、GRPOTrainer
