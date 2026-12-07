# 15 可解釋性、多模態與社會影響

> 對應講次：W25 客座 Jing Huang「Model Analysis and Interpretability」；W26 客座 Been Kim「Interpretability」、Lecture 16「Social and Broader Impacts of NLP」、客座 Luke Zettlemoyer「Multimodality」
> 核心論文：Tenney et al. (2019) *BERT Rediscovers the Classical NLP Pipeline*；Sundararajan et al. (2017) *Axiomatic Attribution for Deep Networks*；Vig et al. (2020) *Investigating Gender Bias in Language Models Using Causal Mediation Analysis*；Geiger et al. *Causal Abstraction*；Chameleon (2024)；Transfusion (2024)；Mixture-of-Transformers (2024)；Visual Sketchpad (2024)

## 學習目標

- 掌握模型分析的主要方法：行為測試、探針（probing）、歸因（attribution）、因果介入（causal intervention）
- 理解 Integrated Gradients 的公理化動機
- 理解機制可解釋性（mechanistic interpretability）的基本概念：電路、induction heads、疊加與稀疏自編碼器
- 了解多模態 LLM 的兩大路線：late fusion 與 early fusion
- 思考 NLP 系統的社會風險

---

# Part A：模型分析與可解釋性

## 1. 為什麼要理解模型？

- **除錯**：模型為何失敗？是捷徑學習還是真的理解？
- **信任與安全**：部署在醫療、法律等高風險場景前，需要知道模型的決策依據
- **科學好奇**：神經網路內部到底學到了什麼語言結構？
- **控制**：理解之後才能精準地修改模型行為（knowledge editing、steering）

分析的層次（由外而內）：

```
行為層（黑箱）  →  表示層（探針） →  歸因（哪些輸入重要） →  因果機制（哪些元件負責）
```

## 2. 行為分析：模型會被什麼騙？

### 2.1 對抗樣本與挑戰集

- **Jia & Liang (2017)**：在 SQuAD 段落中加入干擾句，模型 F1 從 ~75 降到 ~36
- **HANS**（McCoy et al. 2019）：NLI 模型依賴「詞彙重疊」捷徑——「The doctor paid the actor」⇒「The actor paid the doctor」也被判為蘊含
- **CheckList**（Ribeiro et al. 2020）：像軟體測試一樣，系統性地設計最小功能測試（MFT）、不變性測試（INV）、方向性期望測試（DIR）

### 2.2 教訓

**在 i.i.d. 測試集上的高分 ≠ 學到了我們想要的能力。** 模型常學到資料集中的捷徑（spurious correlations）。

## 3. 探針（Probing）

### 3.1 做法

凍結模型，取出某層的表示 $h^{(l)}$，訓練一個**簡單的分類器**（通常是線性的）預測某個語言屬性（詞性、句法深度、指代……）：

$$
\hat{y} = \text{softmax}(W h^{(l)} + b)
$$

若探針準確率高，表示該層的表示**線性可解碼**出該屬性。

### 3.2 BERT Rediscovers the Classical NLP Pipeline（Tenney et al. 2019）

在 BERT 各層做探針，發現各任務最佳的層次依序為：

```
詞性（POS） → 成分句法 → 依存句法 → 語意角色 → 指代消解
  （低層）                                          （高層）
```

——與傳統 NLP pipeline 的順序一致！

**Structural Probe**（Hewitt & Manning 2019）：找到一個線性轉換 $B$，使得轉換後空間中詞與詞的距離 $\Vert B(h_i - h_j)\Vert^2$ 近似它們在**依存句法樹**中的距離。BERT 的表示中隱含了句法樹結構。

### 3.3 探針的限制

- **相關 ≠ 因果**：能從表示中解碼出某屬性，**不代表模型真的使用它**
- 探針本身太強時，可能是探針「學會了」任務，而非表示中有這資訊 → 用**控制任務**（control tasks）比較（Hewitt & Liang 2019）

## 4. 歸因（Attribution）：哪些輸入最重要？

### 4.1 梯度式方法

- **Saliency**： $\left|\frac{\partial f(x)}{\partial x_i}\right|$
- **Gradient × Input**： $x_i \cdot \frac{\partial f}{\partial x_i}$
- 問題：飽和區梯度為 0（例如 ReLU 關閉、sigmoid 飽和），重要的特徵可能被判為不重要

### 4.2 Integrated Gradients（Sundararajan et al. 2017）

**公理化方法**：提出歸因方法應滿足的公理：
1. **敏感度（Sensitivity）**：若輸入與基準只差一個特徵且輸出不同，該特徵的歸因必須非零
2. **實作不變性（Implementation Invariance）**：功能相同的網路，歸因必須相同
3. **完整性（Completeness）**：所有特徵的歸因總和 = $f(x) - f(x')$

**定義**：從基準點 $x'$（如全零嵌入）沿直線到輸入 $x$，累積梯度：

$$
\text{IG}_i(x) = (x_i - x'_i)\int_{\alpha=0}^{1}\frac{\partial f\big(x' + \alpha(x - x')\big)}{\partial x_i}\thinspace d\alpha
$$

實作時用黎曼和近似（20–300 步）：

```python
def integrated_gradients(f, x, baseline, steps=50):
    alphas = torch.linspace(0, 1, steps).view(-1, *[1] * x.dim())
    path = baseline + alphas * (x - baseline)          # (steps, ...)
    path.requires_grad_(True)
    out = f(path).sum()
    grads = torch.autograd.grad(out, path)[0]          # (steps, ...)
    return (x - baseline) * grads.mean(0)              # 完整性：sum ≈ f(x) - f(baseline)
```

### 4.3 注意力權重是解釋嗎？

「Attention is not Explanation」（Jain & Wallace 2019）vs「Attention is not not Explanation」（Wiegreffe & Pinter 2019）：注意力權重與其他歸因方法常不一致，且可以被替換而不改變預測——**注意力權重不能直接當作解釋**，但仍提供部分資訊。

## 5. 因果介入（Causal Intervention）

### 5.1 核心想法

不只「觀察」表示，而是**主動修改**模型內部的某個元件，觀察輸出如何改變——這才能建立**因果**關係。

### 5.2 Activation Patching（Causal Tracing）

1. **乾淨輸入**：「The Eiffel Tower is in」→ 預測「Paris」
2. **破壞輸入**：對主詞嵌入加雜訊 → 預測錯誤
3. **修補**：在破壞的執行中，把某一層、某一位置的激活值**替換成乾淨執行時的值**
4. 若輸出恢復為「Paris」，則該元件對這個事實回憶有因果貢獻

ROME（Meng et al. 2022）用這方法發現事實知識集中在**中間層 MLP、主詞最後一個 token** 的位置，並藉此直接編輯模型知識。

### 5.3 因果中介分析：性別偏見（Vig et al. 2020）

把「The nurse said that ___」中的 nurse 換成 man（介入），觀察 he/she 機率的變化。拆分成：
- **直接效應**：不經過特定元件的影響
- **間接效應**：經過特定神經元或注意力頭傳遞的影響

發現性別偏見集中在**少數注意力頭與神經元**中，且分布稀疏。

### 5.4 因果抽象（Causal Abstraction，Geiger et al.）

**問題**：神經網路是否實作了某個我們能理解的**高階演算法**（如「先判斷 A，再判斷 B」）？

**Interchange Intervention**：把網路中假設對應高階變數 $V$ 的表示，從輸入 A 的執行**換成**輸入 B 的執行中的值；若網路輸出與「在高階演算法中把 $V$ 設成 B 的值」的輸出一致，就支持「該表示編碼了 $V$」。

**DAS（Distributed Alignment Search）**：高階變數不一定對齊單一神經元，而是某個**旋轉後的子空間**，用梯度學習這個旋轉。

## 6. 機制可解釋性（Mechanistic Interpretability）

目標：像逆向工程一樣，找出網路中實作特定行為的**電路（circuits）**。

### 6.1 Induction Heads（Olsson et al. 2022）

兩個注意力頭組成的電路，實作「**[A][B] … [A] → [B]**」的複製模式：
1. **Previous token head**：讓每個位置記住前一個 token 是什麼
2. **Induction head**：找到之前出現過「當前 token」的位置，注意其**下一個** token，並複製它

被認為是 **in-context learning 的重要機制之一**；在訓練過程中突然形成，同時伴隨 ICL 能力的躍升（phase change）。

### 6.2 疊加（Superposition）與稀疏自編碼器（SAE）

- **多義神經元（polysemantic neurons）**：一個神經元對多個不相關的概念都有反應
- **疊加假說**：模型要表示的特徵數量**遠多於**維度數，因此以接近正交的方向**疊加**儲存（與第 02 章詞義線性疊加的想法相呼應！）
- **稀疏自編碼器（Sparse Autoencoder, SAE）**：把激活 $x$ 編碼成高維稀疏表示 $f = \text{ReLU}(W_e x + b_e)$，再解碼 $\hat{x} = W_d f$，損失 $\Vert x - \hat{x}\Vert^2 + \lambda\Vert f\Vert_1$。學到的字典特徵往往是**單一語意（monosemantic）**、可解釋的
- Anthropic 的 *Scaling Monosemanticity*（2024）在 Claude 3 Sonnet 上找到數百萬個可解釋特徵（如「金門大橋」、「程式中的錯誤」、「諂媚」），並能透過放大特徵**操控**（steer）模型行為

## 7. 新觀點：Agentic Interpretability（Been Kim 客座）

傳統可解釋性把模型當作被動研究的對象。新觀點：**既然 LLM 能用語言溝通，就讓模型主動參與解釋**——透過多輪互動，模型協助人類建立對它的心智模型，人類也幫助模型理解人類。
- 挑戰：模型的自我解釋可能不忠實
- 機會：彌合人類與 AI 之間的**知識落差**——例如從 AlphaZero 中發現人類棋手不知道的新概念並教給人類（Schut et al. 2023）
- 「我們無法只用現有的詞彙理解 AI」：可能需要創造新的概念詞彙（neologisms）來溝通 AI 內部的概念

---

# Part B：多模態（Multimodality）

## 8. 多模態 LLM 的兩大路線

### 8.1 Late Fusion（組合式）

```
圖片 → [預訓練視覺編碼器（如 CLIP ViT）] → [投影層/connector] → 視覺 tokens ─┐
                                                                            ├→ [LLM] → 文字
文字 ─────────────────────────────────────────────────────→ 文字 tokens ────┘
```

- **CLIP**（Radford et al. 2021）：用 4 億組圖文對做**對比學習**，學到對齊的圖文表示空間
- **LLaVA**：CLIP ViT + 線性/MLP 投影 + Vicuna/LLaMA，兩階段訓練（對齊預訓練 → 視覺指令微調）
- **Flamingo**：在凍結的 LLM 中插入 gated cross-attention 層
- 優點：重用強大的預訓練元件，便宜
- 缺點：只能**理解**圖片，不能**生成**圖片；模態間的互動較淺

### 8.2 Early Fusion（統一式）

**Chameleon（Meta 2024）**：
- 用 **VQ 影像 tokenizer** 把圖片轉成離散 token（例如 512×512 圖片 → 1024 個 token），與文字 token 放在**同一個詞彙表**
- 單一 Transformer 從頭以下一 token 預測訓練**交錯的圖文序列**
- 能**理解與生成**任意交錯的圖文內容
- 挑戰：訓練不穩定（需要 QK-Norm 等技巧）；離散化損失圖片細節

**Transfusion（Meta 2024）**：
- 文字用**下一 token 預測**（離散）
- 圖片用**擴散模型**（diffusion）目標（連續的 latent patch）
- **同一個 Transformer**，圖片 patch 內部用雙向注意力、整體用因果注意力
- 比 Chameleon 的離散方式在圖片生成上更有效率

**Mixture-of-Transformers（MoT）**：
- 依**模態**分開 FFN、注意力投影、LayerNorm 的參數（類似「按模態路由」的稀疏模型），但全域 self-attention 仍跨模態
- 以約一半的計算量達到與稠密基準相當的表現

### 8.3 多模態推理：Visual Sketchpad

讓多模態 LLM 在推理時能**畫圖**（呼叫程式畫輔助線、標註框、使用視覺專家模型），作為「視覺的 chain-of-thought」，在幾何、圖表、視覺搜尋等任務上顯著提升。

---

# Part C：NLP 的社會影響

## 9. 風險與議題

| 議題 | 說明 | 例子 |
|---|---|---|
| **偏見與歧視** | 模型繼承並放大訓練資料中的社會偏見 | 詞向量的性別刻板印象（第 01 章）；履歷篩選偏見；對方言（如非裔美國人英語）的毒性誤判 |
| **毒性與有害內容** | 生成仇恨、騷擾內容 | RealToxicityPrompts 研究顯示無害提示也可能引發有毒續寫 |
| **錯誤資訊與幻覺** | 流暢但錯誤的內容；大規模假訊息 | 捏造的法律判例被律師引用 |
| **隱私與記憶** | 模型可能逐字記住並洩漏訓練資料中的個資 | 訓練資料萃取攻擊（Carlini et al. 2021） |
| **版權** | 訓練資料的合法性、生成內容與原作的相似 | 多起出版商、作家對 AI 公司的訴訟 |
| **環境成本** | 訓練與推論的能源與碳排 | 大模型訓練的碳足跡；推論量隨使用者規模成長 |
| **勞動** | 資料標註者的工作條件；對就業市場的衝擊 | 內容審核標註者的心理健康問題 |
| **雙重用途（dual use）** | 同一能力可用於善或惡 | 網路攻擊、生物風險、詐騙 |
| **語言不平等** | 資源集中於少數語言 | 第 14 章的 tokenization 成本不公平 |

## 10. 緩解方向

- **資料面**：資料文件化（Datasheets for Datasets）、過濾、去偏
- **模型面**：對齊訓練（第 09 章）、紅隊測試（red teaming）、可解釋性（Part A）
- **評估面**：偏見基準（BBQ、WinoBias、StereoSet）、HELM 的多維度評估（第 11 章）
- **部署面**：Model Cards、使用政策、浮水印與 AI 生成內容偵測、人類監督
- **制度面**：AI 法規（如歐盟 AI Act）、負責任的揭露

> 💭 研究者的責任：在做 final project 時也要思考你的系統可能被如何誤用、對誰造成影響。CS224N 的 final project 報告建議包含「倫理考量（Ethics Statement）」段落。

---

## 重點整理

- 分析方法由外而內：行為測試 → 探針 → 歸因 → 因果介入 → 機制電路
- 探針顯示 BERT 各層依序編碼 POS → 句法 → 語意 → 指代；但探針只代表「可解碼」，不代表「被使用」
- **Integrated Gradients** 滿足敏感度、實作不變性、完整性公理
- **Activation patching / 因果中介分析 / 因果抽象**透過介入建立因果關係
- 機制可解釋性：induction heads、疊加假說、稀疏自編碼器找出單義特徵
- 多模態：late fusion（CLIP + connector + LLM）vs early fusion（Chameleon 離散 token、Transfusion 混合擴散）
- 社會影響：偏見、毒性、幻覺、隱私、版權、環境、勞動、雙重用途、語言不平等

## 自我檢測

1. 為什麼探針準確率高不代表模型「使用」了該資訊？如何更好地驗證？
2. Integrated Gradients 的「完整性」公理是什麼？為什麼普通梯度不滿足？
3. 描述 activation patching 的步驟。
4. 什麼是疊加（superposition）？稀疏自編碼器如何幫助理解它？
5. Chameleon 與 LLaVA 架構的主要差異是什麼？各有什麼優缺點？
6. 舉一個你 final project 的系統可能造成社會風險的例子，並提出緩解方式。

<details>
<summary>參考答案</summary>

1. 探針只證明資訊「線性可解碼」，模型的下游計算可能完全沒用到它；應使用因果介入（如移除或替換該資訊的子空間後觀察輸出是否改變，例如 INLP、interchange intervention）。
2. 所有特徵的歸因總和等於 $f(x) - f(x')$。普通梯度只是某一點的局部斜率，在飽和區為 0，總和與輸出差無關。
3. 執行乾淨輸入並記錄激活 → 執行破壞輸入 → 在破壞執行中把某元件的激活替換成乾淨的值 → 測量輸出恢復程度，以此衡量該元件的因果貢獻。
4. 模型用少於特徵數量的維度、以近似正交的方向同時表示大量稀疏特徵，導致神經元多義；SAE 把激活投影到更高維、稀疏的字典空間，讓每個字典元素對應單一可解釋的特徵。
5. LLaVA：預訓練視覺編碼器 + 投影 + LLM，只能理解圖片、訓練便宜、重用現有模型；Chameleon：圖片離散化為 token 與文字共享詞彙表，單一模型從頭訓練，可理解與生成交錯的圖文，但訓練昂貴且不穩定、影像離散化會損失細節。
6. 例：情感分析模型對特定方言或族群用語誤判為負面/有毒 → 用分群評估（各族群的錯誤率）檢查、增加多樣化訓練資料、在報告中揭露限制。

</details>

## 延伸閱讀

- Belinkov & Glass (2019). *Analysis Methods in Neural Language Processing: A Survey*
- Hewitt & Manning (2019). *A Structural Probe for Finding Syntax in Word Representations*
- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits*（Anthropic）
- Templeton et al. (2024). *Scaling Monosemanticity*（Anthropic）
- Bender et al. (2021). *On the Dangers of Stochastic Parrots*
- Weidinger et al. (2021). *Ethical and Social Risks of Harm from Language Models*
