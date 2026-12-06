# Stanford CS224N：深度學習自然語言處理 — 繁體中文共筆

> **Stanford CS224N: Natural Language Processing with Deep Learning**
> 以 Winter 2025（Diyi Yang、Tatsunori Hashimoto）與 Winter 2026（Diyi Yang、Yejin Choi）兩個版本的課程大綱為主軸，
> 並補上歷年經典內容（2019–2024，Christopher Manning 主講時期）的依存句法分析、機器翻譯等主題。

這份共筆的目標是：**讀完筆記 + 做完作業，就能從零理解現代 NLP 與大型語言模型（LLM）的核心原理。**
每一章都包含「直覺 → 數學推導 → 程式實作 → 重點整理 → 自我檢測」五個部分。

---

## 📚 目錄

| 章節 | 主題 | 對應講次（W25 / W26） | 難度 |
|:---:|---|:---:|:---:|
| 00 | [數學與工具先備知識](notes/00-math-prerequisites.md) | Python / PyTorch Review | ⭐ |
| 01 | [NLP 簡史與詞向量（word2vec）](notes/01-word-vectors-word2vec.md) | L1 / L1–L2 | ⭐⭐ |
| 02 | [GloVe、詞向量評估與詞義](notes/02-glove-and-evaluation.md) | L2 / L2 | ⭐⭐ |
| 03 | [神經網路與反向傳播](notes/03-neural-networks-backprop.md) | L3 / L3 | ⭐⭐⭐ |
| 04 | [依存句法分析（Dependency Parsing）](notes/04-dependency-parsing.md) | L4 / — | ⭐⭐ |
| 05 | [語言模型與 RNN](notes/05-language-models-rnn.md) | L5 / L4 | ⭐⭐⭐ |
| 06 | [LSTM、Seq2Seq、機器翻譯與注意力機制](notes/06-lstm-seq2seq-attention.md) | L6 / L4 | ⭐⭐⭐ |
| 07 | [Transformer 完全解析](notes/07-transformers.md) | L8 / L5 | ⭐⭐⭐⭐ |
| 08 | [預訓練：BERT、GPT、T5 與 Scaling Laws](notes/08-pretraining.md) | L9 / L7 | ⭐⭐⭐ |
| 09 | [後訓練：SFT、RLHF、DPO](notes/09-post-training.md) | L10 / L8 | ⭐⭐⭐⭐ |
| 10 | [高效適配：Prompting 與 PEFT（LoRA 等）](notes/10-efficient-adaptation.md) | L11 / L9 | ⭐⭐⭐ |
| 11 | [基準測試與評估](notes/11-benchmarking-evaluation.md) | L12 / L11 | ⭐⭐ |
| 12 | [問答、檢索增強生成（RAG）與 Agent](notes/12-qa-rag-agents.md) | L13 + 客座 / L10 | ⭐⭐⭐ |
| 13 | [推理（Reasoning）：CoT、RL for LLM、Test-time Compute](notes/13-reasoning.md) | 客座 / L12–L13 | ⭐⭐⭐⭐ |
| 14 | [Tokenization 與多語言](notes/14-tokenization-multilingual.md) | — / L14 | ⭐⭐ |
| 15 | [可解釋性、多模態與社會影響](notes/15-interpretability-multimodal-impacts.md) | 客座 / L15–L18 | ⭐⭐⭐ |
| 16 | [Final Project 實務技巧](notes/16-final-project-tips.md) | L7 / L6 | ⭐⭐ |

**其他資源**

- 📝 [作業導讀（A1–A4 + Default Final Project）](assignments/README.md)
- 💻 [可執行的範例程式（NumPy 版 word2vec、Attention、Transformer）](code/README.md)
- 📖 [中英術語對照表](glossary.md)
- 🤝 [共筆貢獻指南](CONTRIBUTING.md)

---

## 🗺️ 建議學習路線

```
第 1 週  00 先備知識 → 01 word2vec → 02 GloVe                      → 作業 A1
第 2 週  03 反向傳播 → 04 依存句法分析                               → 作業 A2
第 3 週  05 語言模型/RNN → 06 LSTM/Seq2Seq/Attention               → （舊版 A3：NMT）
第 4 週  07 Transformer（最重要！反覆讀）                            → 作業 A3（Self-attention）
第 5 週  08 預訓練 → 14 Tokenization
第 6 週  09 後訓練 → 10 PEFT                                         → 作業 A4
第 7 週  11 評估 → 12 RAG/Agent
第 8 週  13 推理 → 15 可解釋性/多模態
第 9–10 週  16 Final Project 技巧 → 動手做 Default Project（minGPT-2）
```

**兩條學習路徑：**

1. **經典 NLP 路線**（想打穩基礎、面試常考）：00 → 01 → 02 → 03 → 04 → 05 → 06 → 07
2. **LLM 速成路線**（已有深度學習基礎）：03 → 07 → 08 → 14 → 09 → 10 → 11 → 12 → 13

---

## 🧭 課程版本說明

CS224N 每年都會大幅更新，以下是近兩年的差異（依官方課程網頁整理）：

| 項目 | Winter 2025 | Winter 2026 |
|---|---|---|
| 主講 | Diyi Yang、Tatsunori Hashimoto | Diyi Yang、Yejin Choi |
| A1 (6%) | 詞向量入門 | 詞向量入門 |
| A2 (14%) | 神經網路基礎、張量微分、依存句法分析 | 同左 |
| A3 (14%) | Seq2Seq + Attention + Subword 的神經機器翻譯 | Self-attention 與 Transformer |
| A4 (14%) | Transformer 的自監督預訓練與微調 | LLM 基準測試與評估 |
| Final Project (49%) | Default：實作極簡 GPT-2 並應用於 3 個下游任務 | 同左 |
| 新增主題 | QA & Knowledge、客座：Retrieval LM、Reasoning | Agents/RAG、Reasoning 1 & 2、Tokenization、Multimodality |

成績組成（兩年相同）：作業 48%、Final Project 49%（Proposal 8% / Milestone 6% / Poster 3% / Report 32%）、參與 3%。

> ⚠️ 官方網頁特別提醒：作業每年都會變動，請勿直接沿用舊年度作業。本共筆的作業導讀以「理解概念」為目的，**不提供可直接繳交的完整解答**，請遵守 Stanford Honor Code。

---

## 🔗 參考資源

### 官方資源
- 課程首頁（Winter 2026）：<https://web.stanford.edu/class/cs224n/>
- Winter 2025 封存頁：<https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1254/>
- 2023 年錄影（YouTube, Stanford Online）：搜尋 “Stanford CS224N NLP with Deep Learning 2023”
- 教科書：Jurafsky & Martin, *Speech and Language Processing*（3rd ed. draft）<https://web.stanford.edu/~jurafsky/slp3/>

### 本共筆整理時參考的社群筆記（GitHub）
| Repo | 語言 | 說明 |
|---|---|---|
| [apachecn/stanford-cs224n-notes-zh](https://github.com/apachecn/stanford-cs224n-notes-zh) | 簡中 | 早期中文筆記，2020 年後停更 |
| [LooperXX/CS224n-Resource](https://github.com/LooperXX/CS224n-Resource) | 簡中 | 2019 版完整中文筆記與資源 |
| [PKUFlyingPig/CS224n](https://github.com/PKUFlyingPig/CS224n) | 英 | 筆記、投影片與作業（2019 版） |
| [jaaack-wang/Notes-for-Stanford-CS224N-NLP-with-Deep-Learning](https://github.com/jaaack-wang/Notes-for-Stanford-CS224N-NLP-with-Deep-Learning) | 英 | 依講次整理的英文筆記（已封存） |
| [zhanlaoban/cs224n-stanford-2017-learning-notes](https://github.com/zhanlaoban/cs224n-stanford-2017-learning-notes) | 簡中 | 2017 版個人心得筆記 |

> 以上 repo 多基於 2019–2021 版課程，本共筆在其架構上**重新以繁體中文撰寫**，並大幅擴充 2024 年後新增的 LLM 主題（後訓練、PEFT、評估、RAG、推理）。

### 延伸閱讀
- *The Illustrated Transformer*（Jay Alammar）
- Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out*（YouTube）
- *Dive into Deep Learning*（d2l.ai，有中文版）
- Hugging Face NLP Course：<https://huggingface.co/learn/nlp-course>

---

## 📄 授權

本共筆內容採用 [CC BY-NC-SA 4.0](LICENSE) 授權：可自由分享與改作，但須標示出處、非商業使用，並以相同方式分享。
課程投影片與作業版權屬於 Stanford University 及原作者，本 repo 不重新散布任何官方投影片。

---

## ✍️ 共筆說明

這是一份**歡迎大家一起維護的共筆**。發現錯誤、想補充推導、或課程有新版本，請參考 [CONTRIBUTING.md](CONTRIBUTING.md) 發 Issue 或 Pull Request。
