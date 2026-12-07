# 13 推理（Reasoning）：CoT、RL for LLM、Test-time Compute

> 對應講次：W26 Lecture 12「Reasoning 1」、Lecture 13「Reasoning 2」；W25 客座 Noam Brown「Reasoning」
> 核心論文：Wei et al. (2022) *Chain-of-Thought Prompting*；Wang et al. (2023) *Self-Consistency*；Lightman et al. (2023) *Let's Verify Step by Step*；Snell et al. (2024) *Scaling LLM Test-Time Compute Optimally*；DeepSeek-AI (2025) *DeepSeek-R1*；Yu et al. (2025) *DAPO*；Leviathan et al. (2023) *Fast Inference from Transformers via Speculative Decoding*；OpenAI (2024) *Learning to Reason with LLMs* / *o1 System Card*

## 學習目標

- 理解 Chain-of-Thought 與 Self-Consistency
- 區分**結果獎勵模型**（ORM）與**過程獎勵模型（PRM）**
- 理解 **test-time compute scaling**：用推論時的計算換取更好表現
- **掌握 GRPO 演算法**與 DeepSeek-R1 的訓練流程
- 了解 DAPO 等改良，以及 speculative decoding 等推論加速

---

## 1. 什麼是「推理」？

在 LLM 語境中，「推理」通常指：解決需要**多步驟**思考的問題——數學、程式、邏輯謎題、科學問題、規劃。特色是：
- 單憑「直覺」（一次前向傳播）不容易得到正確答案
- 有可驗證的正確答案（便於訓練與評估）

**核心洞見**：Transformer 每產生一個 token 的計算量是固定的。要解決更難的問題，需要**產生更多 token**——讓模型「邊寫邊想」。

---

## 2. Prompting 時代的推理技術

### 2.1 Chain-of-Thought（CoT）

見第 10 章。重點回顧：
- Few-shot CoT（給推理範例）、Zero-shot CoT（"Let's think step by step"）
- 對大模型才有效；在 GSM8K 上把 PaLM 540B 從 ~18% 提升到 ~57%

### 2.2 Self-Consistency（Wang et al. 2023）

**對同一問題取樣多條推理路徑，對最終答案做多數決（majority voting）**：

```
問題 → 取樣（temperature > 0）
  路徑 1：... 所以答案是 18  ┐
  路徑 2：... 所以答案是 26  ├→ 多數決 → 18
  路徑 3：... 所以答案是 18  ┘
```

直覺：正確的推理路徑往往殊途同歸到同一個答案；錯誤的路徑則各錯各的。
- 在 GSM8K 上比單一 CoT 再提升 ~17%（PaLM 540B）
- 數學形式上是對推理路徑 $r$ 做邊際化： $\arg\max_a \sum_r p(r, a\mid x)$ 的近似

### 2.3 其他推理時的搜尋方法

- **Tree of Thoughts**：把推理視為樹搜尋，每個節點是一個中間步驟，用 LLM 自評並做 BFS/DFS
- **Best-of-N**：取樣 $N$ 個答案，用驗證器（verifier / 獎勵模型）選最好的
- **Beam search over steps**：以 PRM 對每一步打分，保留最佳的部分解

---

## 3. 驗證器：ORM vs PRM

### 3.1 結果獎勵模型（Outcome Reward Model, ORM）

只根據**最終答案**判斷整個解法是否正確。訓練資料容易取得（只需比對答案）。
- 問題：推理過程錯誤但答案碰巧正確的解法也會被獎勵

### 3.2 過程獎勵模型（Process Reward Model, PRM）

**Lightman et al. (2023) *Let's Verify Step by Step***（OpenAI）：
- 對解法的**每一步**標註正確 / 錯誤 / 中性
- 釋出 **PRM800K** 資料集（80 萬個步驟級人工標註）
- 解法分數 = 所有步驟正確機率的乘積
- 在 MATH 資料集上以 best-of-1860 選答，**PRM（78.2%）明顯勝過 ORM（72.4%）與多數決（69.6%）**

| | ORM | PRM |
|---|---|---|
| 監督訊號 | 最終答案 | 每一步 |
| 標註成本 | 低 | 高 |
| 信用分配（credit assignment） | 困難 | 精確定位錯誤步驟 |
| 可解釋性與安全 | 較差 | 較好（獎勵「正確的過程」而非「結果」） |

**後續**：Math-Shepherd 等方法用蒙地卡羅 rollout **自動**估計每一步的正確率，降低標註成本。

---

## 4. Test-Time Compute Scaling

### 4.1 核心問題

**Snell et al. (2024)**：給定固定的推論計算預算，如何最有效地使用？比較：
1. **平行取樣 + 驗證器**（best-of-N、beam search with PRM）
2. **序列修正**（讓模型反覆修改自己的答案）

主要發現：
- **最佳策略取決於問題難度**：簡單問題適合序列修正，難問題適合平行搜尋
- 依難度自適應分配計算（compute-optimal），效率可比 best-of-N 高約 4 倍
- 在某些情況下，**小模型 + 更多推論計算 可以勝過 14 倍大的模型**

### 4.2 兩個 Scaling 維度

```
傳統：表現 ↑ ← 預訓練計算 ↑（更大的模型、更多資料）
新的：表現 ↑ ← 推論計算 ↑（更長的思考、更多取樣）
```

OpenAI o1（2024）展示：**RL 訓練計算**與**推論時思考時間**兩者都呈現平滑的 scaling 趨勢。

### 4.3 Noam Brown 的觀點（W25 客座）

來自遊戲 AI 的經驗（撲克 Libratus/Pluribus、外交遊戲 Cicero）：
- 在撲克 AI 中，加入**推論時的搜尋**帶來的提升，相當於把模型放大數萬倍
- AlphaGo 等系統的強大很大程度來自**測試時搜尋（MCTS）**
- LLM 長期以來只用「一次前向」作答，相當於「只靠直覺」的系統 1；推理模型則加入了「慢思考」的系統 2

---

## 5. 用 RL 訓練推理模型

### 5.1 為什麼用 RL？

- SFT 需要高品質的推理過程示範，昂貴且受限於人類（或教師模型）的能力
- 數學與程式有**可驗證的答案** → 可以用**規則式獎勵**（答案對=1、錯=0）做 RL
- 模型可以**自己探索**出有效的推理策略

這稱為 **RLVR（Reinforcement Learning with Verifiable Rewards）**。

### 5.2 GRPO（Group Relative Policy Optimization）⭐

DeepSeekMath（Shao et al. 2024）提出，DeepSeek-R1 使用。**核心改動：不需要價值模型（critic）**。

對每個問題 $q$，從舊策略取樣一組 $G$ 個回答 $\lbrace o_1, \dots, o_G\rbrace$，得到獎勵 $\lbrace r_1, \dots, r_G\rbrace$，用**組內標準化**計算 advantage：

$$
\hat{A}_i = \frac{r_i - \text{mean}(\lbrace r_1, \dots, r_G\rbrace)}{\text{std}(\lbrace r_1, \dots, r_G\rbrace)}
$$

該回答中每個 token 都用同一個 $\hat{A}_i$。目標函數（PPO 風格的裁剪 + KL 懲罰）：

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\Big(\rho_{i,t}\hat{A}_i,\  \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\Big) - \beta D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\text{ref}})\right]
$$

其中 $\rho_{i,t} = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})}{\pi_{\theta_{\text{old}}}(o_{i,t}\mid q, o_{i,\lt t})}$ 是重要性比值。

**直覺**：同一題的多個回答互相比較——比平均好的回答被強化，比平均差的被抑制。組平均就是 baseline，不需要另外學價值函數。

```python
def grpo_advantages(rewards, eps=1e-6):
    """rewards: (num_prompts, G)"""
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True)
    return (rewards - mean) / (std + eps)          # 每個回答一個 advantage

def grpo_loss(logp_new, logp_old, adv, mask, clip_eps=0.2):
    """logp_*: (B, T) token log probs; adv: (B,); mask: (B, T) 回應 token"""
    ratio = torch.exp(logp_new - logp_old)
    a = adv.unsqueeze(1)
    unclipped = ratio * a
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a
    per_token = -torch.min(unclipped, clipped)
    per_seq = (per_token * mask).sum(1) / mask.sum(1)   # 每個回答內對 token 平均
    return per_seq.mean()                               # （此處省略 KL 項）
```

### 5.3 DeepSeek-R1（2025）

#### R1-Zero：純 RL，不經 SFT
- 從基礎模型（DeepSeek-V3-Base）**直接**做 GRPO
- 獎勵：**準確性獎勵**（答案是否正確）+ **格式獎勵**（推理放在 `<think>...</think>` 中）
- 刻意不用神經網路獎勵模型（避免獎勵駭客）
- **湧現行為**：
  - 回答長度隨訓練**自然增加**（模型學會「想更久」）
  - 出現**反思**與**自我驗證**——著名的「**aha moment**」：模型在推理中寫下「等等，讓我重新檢查一下……」
  - AIME 2024 pass@1 從 15.6% 提升到 71.0%（多數決 86.7%）
- 問題：可讀性差、中英混雜

#### R1 的完整流程
```
1. 冷啟動 SFT：少量（數千筆）高品質長 CoT 資料 → 提升可讀性
2. 推理導向 RL（GRPO）+ 語言一致性獎勵
3. 拒絕取樣（rejection sampling）：用 RL 模型產生大量推理資料，只保留正確的
   + 一般領域 SFT 資料 → 再做一次 SFT（約 80 萬筆）
4. 全場景 RL：推理任務用規則獎勵、一般任務用偏好獎勵模型（有幫助、無害）
```

#### 蒸餾（Distillation）
用 R1 產生的 80 萬筆資料直接 SFT 小模型（Qwen、LLaMA 1.5B–70B）：
- **蒸餾後的小模型推理能力大幅提升**，例如 R1-Distill-Qwen-7B 在 AIME 上勝過許多更大的非推理模型
- 而且**蒸餾比在小模型上直接做 RL 更有效**——大模型探索出的推理模式可以傳承給小模型

### 5.4 DAPO（Yu et al. 2025）：GRPO 的改良

ByteDance Seed 團隊開源的大規模 RL 系統，指出 GRPO 的幾個問題並提出修正：

| 技巧 | 問題 | 做法 |
|---|---|---|
| **Clip-Higher** | 對稱裁剪限制低機率 token 的提升 → **熵崩潰（entropy collapse）**，探索不足 | 解耦上下界： $\epsilon_{\text{low}} = 0.2$、 $\epsilon_{\text{high}} = 0.28$ |
| **Dynamic Sampling** | 一組回答全對或全錯時 advantage 全為 0 → 無梯度，浪費計算 | 過濾掉這些組，持續取樣直到 batch 填滿有效樣本 |
| **Token-Level Policy Gradient Loss** | GRPO 先在序列內平均再跨序列平均，**長回答中每個 token 權重較低** | 改為在所有 token 上直接平均 |
| **Overlong Reward Shaping** | 被截斷的過長回答直接給負獎勵會引入雜訊 | 對超長回答使用軟性長度懲罰 |

同時**移除 KL 懲罰**（推理 RL 中模型本來就應該大幅偏離初始分布）。用 Qwen2.5-32B 基礎模型在 AIME 2024 達到 50 分。

### 5.5 推理模型的開放問題

- **過度思考（overthinking）**：簡單問題也寫很長的推理，浪費計算
- **推理過程的忠實度（faithfulness）**：模型寫出的 CoT 是否真的反映其內部計算？
- **泛化**：在數學/程式上訓練的推理能力，能否遷移到其他領域？
- **獎勵設計**：無法自動驗證的任務（寫作、開放式問題）怎麼辦？

---

## 6. 推論加速：Speculative Decoding

推理模型產生大量 token，推論成本很高。**Speculative decoding**（Leviathan et al. 2023）在**不改變輸出分布**的前提下加速：

1. 用小而快的**草稿模型（draft model）** $q$ 自迴歸地產生 $\gamma$ 個候選 token
2. 用大模型（目標模型） $p$ **一次前向**平行計算這 $\gamma$ 個位置的機率
3. 從左到右逐一驗證：對候選 token $x$，以機率 $\min\left(1, \frac{p(x)}{q(x)}\right)$ 接受
4. 第一個被拒絕的位置，從修正分布 $\text{norm}(\max(0, p - q))$ 重新取樣，之後的候選全部丟棄

**數學保證**：這個接受-拒絕程序產生的樣本**分布與直接從 $p$ 取樣完全相同**。

**加速原理**：大模型推論受**記憶體頻寬**限制（每步都要讀取全部權重），一次驗證 $\gamma$ 個 token 的成本與產生 1 個 token 相近。草稿模型猜對越多，加速越多（通常 2–3 倍）。

變體：Medusa（多個預測頭）、EAGLE、lookahead decoding、self-speculative decoding。

---

## 7. 相關：RoPE 與長上下文推理

W26 Reasoning 2 的閱讀材料包含 RoFormer：推理模型需要**很長的上下文**（數萬 token 的思考過程），而長上下文能力仰賴位置編碼的設計與擴展（RoPE 的頻率調整，見第 07 章 §3.1(d)）。

---

## 重點整理

- 推理 = 多步驟問題；關鍵是讓模型用更多 token「思考」
- **Self-consistency**：多條路徑 + 多數決
- **ORM vs PRM**：PRM 對每一步給回饋，信用分配更精確（Let's Verify Step by Step）
- **Test-time compute**：依問題難度分配推論計算；小模型 + 更多思考可勝過大模型
- **GRPO**：同一題取樣一組回答，用組內標準化獎勵作為 advantage，**不需要 critic**
- **DeepSeek-R1-Zero**：純 RL + 規則獎勵就能湧現長推理、反思（aha moment）；R1 加入冷啟動 SFT 等多階段；蒸餾到小模型很有效
- **DAPO**：Clip-Higher、動態取樣、token 級損失、超長懲罰；移除 KL
- **Speculative decoding**：草稿模型猜、大模型驗證，分布完全不變

## 自我檢測

1. 為什麼 self-consistency 比單次 greedy CoT 更準確？
2. PRM 相較於 ORM 的主要優勢是什麼？主要成本是什麼？
3. GRPO 如何在沒有價值模型的情況下估計 advantage？若一組回答全部正確，會發生什麼事？
4. DeepSeek-R1-Zero 為什麼刻意不使用神經網路獎勵模型？
5. DAPO 的 Clip-Higher 為什麼能防止熵崩潰？
6. 證明（或解釋）speculative decoding 不會改變輸出分布的直覺。

<details>
<summary>參考答案</summary>

1. 單次取樣可能走錯一步就全錯；多條獨立路徑中，正確推理傾向收斂到同一答案，錯誤則分散，多數決能過濾隨機錯誤。
2. 優勢：精確定位錯誤步驟、更好的信用分配、獎勵正確的推理過程（不只是結果）；成本：需要步驟級標註（人工或昂貴的蒙地卡羅估計）。
3. 用同一題多個回答的獎勵平均作為 baseline，標準化後作為 advantage。若全部正確（或全部錯誤），標準化後 advantage 全為 0（std 為 0 時需 eps 處理），這組不提供梯度——這正是 DAPO dynamic sampling 要解決的問題。
4. 大規模 RL 中，策略會找到神經獎勵模型的漏洞（獎勵駭客）；且重新訓練獎勵模型需要額外資源並使流程複雜。規則式獎勵（答案比對）難以被駭客。
5. 對稱裁剪下，低機率 token 的比值上限 $1+\epsilon$ 對應的絕對機率提升很小（例如 0.01 → 0.012），探索性 token 很難被強化；提高上界讓這些 token 有更多提升空間，維持策略的多樣性（熵）。
6. 每個位置接受 $x$ 的機率為 $q(x)\min(1, p(x)/q(x)) = \min(q(x), p(x))$；被拒絕時從 $\max(0, p - q)$（正規化後）取樣。兩部分加總恰好等於 $p(x)$。

</details>

## 延伸閱讀

- Wei et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*
- Lightman et al. (2023). *Let's Verify Step by Step*
- Snell et al. (2024). *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*
- DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*
- Yu et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*
- Leviathan, Kalman & Matias (2023). *Fast Inference from Transformers via Speculative Decoding*
