# 16 Final Project 實務技巧

> 對應講次：W25 Lecture 7、W26 Lecture 6「Final Projects: Custom and Default; Practical Tips」
> 核心閱讀：Goodfellow et al. *Deep Learning* Ch. 11「Practical Methodology」

Final project 佔總成績 49%（Proposal 8% / Milestone 6% / Poster 3% / Report 32%），可 1–3 人一組。這章整理做出好專題的方法論，也適用於任何 NLP 研究或工作中的模型開發。

## 1. Default vs Custom Project

| | Default Project | Custom Project |
|---|---|---|
| 內容 | 實作極簡 GPT-2，並應用在 3 個下游任務上（近年版本為情感分類、改寫偵測、十四行詩生成等，以當年官方說明為準） | 自選題目 |
| 優點 | 有明確框架、基準線、排行榜；適合第一次做 NLP 專題 | 自由度高；可以結合自己的研究或興趣 |
| 缺點 | 創意空間較有限；要做出「延伸」才能拿高分 | 需要自己找資料、定義問題與評估，風險較高 |
| 建議 | 想打穩基礎、時間有限 | 已有明確想法、有可用資料、或有研究經驗 |

Default project 的典型延伸方向：
- 多任務學習（共享 GPT-2 主幹，不同任務頭）、梯度手術（gradient surgery / PCGrad）
- 參數高效微調（LoRA，第 10 章）、對比學習（SimCSE）
- 更好的解碼策略、RL 或 DPO 微調生成任務（第 09 章）
- 資料增強、正則化、集成學習

## 2. 如何選題（Custom）

好的專題通常屬於以下類型之一：
1. **應用**：把現有方法應用到一個新的、有趣的任務或資料集（例：繁體中文的某個任務）
2. **新方法/架構**：提出改良並與基準比較
3. **分析**：深入分析模型的行為（可解釋性、偏見、強健性）
4. **理論**：較少見

**找題目的地方**：
- ACL Anthology（<https://aclanthology.org/>）：ACL、EMNLP、NAACL 論文
- arXiv cs.CL；Papers with Code 的 SOTA 排行榜
- Hugging Face Datasets / Models
- Kaggle 競賽
- 自己生活或研究中遇到的語言問題

**可行性檢查**：
- ✅ 資料**現在就拿得到**嗎？（不要把時間花在收集資料上）
- ✅ 有**自動評估指標**嗎？
- ✅ 運算資源夠嗎？（課程提供的雲端額度有限）
- ✅ 能在數週內跑出基準線嗎？

## 3. 實驗方法論

### 3.1 資料切分

```
訓練集（train）  ──→ 訓練參數
開發集（dev）    ──→ 調超參數、選模型、早停（可以看很多次）
測試集（test）   ──→ 最後只用一次！回報最終結果
```

⚠️ **絕對不要在測試集上調參數**——這會高估你的表現。若資料集沒有 dev set，從訓練集切出 10%。

### 3.2 先建立基準線（Baseline）

1. **最簡單的基準**：多數類別、隨機、關鍵字規則、邏輯迴歸 + TF-IDF
2. **強基準**：現有的 SOTA 或預訓練模型直接微調
3. **你的方法**

沒有基準線，無法知道你的方法好不好。很多時候簡單基準已經很強。

### 3.3 迭代開發流程

```
1. 從小開始：先在極小資料（如 100 筆）上確認能過擬合（loss → 0）
   → 若無法過擬合，代表程式有 bug 或模型容量不足
2. 用完整資料訓練簡單模型，確認 pipeline 正確
3. 逐步加入複雜度，每次只改一個變因
4. 每個改變都在 dev set 上驗證
5. 記錄所有實驗（設定、結果、隨機種子）
```

### 3.4 除錯清單

| 症狀 | 可能原因 |
|---|---|
| Loss 不下降 | 學習率太大/太小；資料與標籤沒對齊；梯度沒流到參數（`requires_grad`、`detach`） |
| Loss 變 NaN | 學習率太大；log(0)；除以 0；梯度爆炸（加梯度裁剪） |
| 訓練好、驗證差 | 過擬合 → 正則化、dropout、更多資料、早停 |
| 訓練、驗證都差 | 欠擬合 → 更大模型、更久訓練、檢查 bug |
| 結果每次差很多 | 隨機性高 → 多個種子取平均、增大 dev set |
| 好到不可思議 | **資料洩漏**（測試資料出現在訓練集）！ |

### 3.5 超參數搜尋

- 最重要：**學習率**（對數尺度搜尋：1e-5, 3e-5, 1e-4, 3e-4, 1e-3）
- 其次：batch size、dropout、warmup、權重衰減、模型大小
- **隨機搜尋優於網格搜尋**（Bergstra & Bengio 2012）：重要的超參數通常只有少數幾個，隨機搜尋在每個維度上嘗試更多不同的值
- 工具：Weights & Biases（W&B）、TensorBoard 記錄實驗

### 3.6 分析與消融實驗（Ablation Study）

好的報告不只說「我的方法比較好」，還要說**為什麼**：
- **消融實驗**：逐一拿掉方法中的元件，看哪個最重要
- **錯誤分析**：手動檢視 50–100 個錯誤樣本，歸類錯誤類型
- **定性範例**：展示模型的輸出（好的與壞的）
- **統計顯著性**：多個種子的平均與標準差（第 11 章）

## 4. 撰寫報告

建議結構（類似 ACL 論文，通常 6–8 頁）：

1. **Abstract**：一段話說明問題、方法、主要結果
2. **Introduction**：動機、問題重要性、你的貢獻（條列）
3. **Related Work**：相關研究與你的差異
4. **Approach**：方法細節（數學式、架構圖）；清楚標示哪些是你自己實作/提出的
5. **Experiments**：資料、評估方法、實驗細節（超參數、運算資源）、結果表格
6. **Analysis**：消融、錯誤分析、定性範例
7. **Conclusion**：總結、限制、未來方向
8. **Ethics Statement**：潛在風險與緩解

**寫作技巧**：
- 圖表要能**獨立閱讀**（完整的標題與說明）
- 結果表格中**粗體標出最佳**，並包含基準線
- 誠實報告負面結果——「這個方法沒有效，因為……」也是有價值的貢獻
- 引用所有使用的程式碼、資料與模型

## 5. 時程建議（10 週課程）

| 週次 | 里程碑 |
|---|---|
| 第 4–5 週 | 組隊、選題、讀相關論文 → **Proposal**（含文獻回顧） |
| 第 6–7 週 | 資料處理、基準線跑通 |
| 第 8 週 | **Milestone**：至少要有基準線結果與初步實驗 |
| 第 9 週 | 主要實驗、消融、分析 |
| 第 10 週 | 撰寫報告、製作海報 |

> ⏰ 最常見的失敗：太晚開始、太晚跑出第一個結果。**第一個端到端的 baseline 越早跑通越好。**

## 6. 運算資源小技巧

- 先在 CPU / 小 GPU 上除錯，確定沒問題再上大 GPU
- **混合精度訓練**（`torch.autocast` + bf16）：省記憶體、加速
- **梯度累積**：batch 放不下時，累積多個小 batch 的梯度再更新
- **梯度檢查點（gradient checkpointing）**：用計算換記憶體
- 預先把資料 tokenize 好並快取
- 長時間訓練要定期存 checkpoint，避免當機白跑

```python
scaler_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
accum = 4
for step, batch in enumerate(loader):
    with scaler_ctx:
        loss = model(**batch).loss / accum
    loss.backward()
    if (step + 1) % accum == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
```

---

## 重點整理

- Default project（GPT-2 + 下游任務）適合打基礎；custom project 自由但風險較高
- 選題前確認：資料、評估指標、運算資源都可行
- train / dev / test 嚴格分開；**測試集只用一次**
- 先建立基準線；先在小資料上過擬合確認 pipeline 正確
- 一次改一個變因；記錄所有實驗；學習率最重要
- 報告要有消融、錯誤分析、定性範例與倫理考量

## 延伸閱讀

- Goodfellow et al. *Deep Learning* Ch. 11 Practical Methodology
- Andrej Karpathy. *A Recipe for Training Neural Networks*（部落格）
- Google. *Deep Learning Tuning Playbook*（GitHub）
- 歷屆 CS224N 優秀 final project 報告（課程網頁的 Project 頁面）
