# 中英術語對照表

依英文字母排序。括號內數字為主要出現章節。

| English | 中文 | 簡述 |
|---|---|---|
| Activation Patching | 激活修補 | 用乾淨執行的激活替換破壞執行的激活以測因果效應（15） |
| Adapter | 適配器 | 插入 Transformer 層中的小瓶頸網路（10） |
| Agent | 代理 / 智慧體 | 能推理並採取行動的 LLM 系統（12） |
| Alignment | 對齊 | 讓模型行為符合人類意圖與價值（09） |
| Arc-standard | 標準弧轉移系統 | 依存剖析的 SHIFT / LEFT-ARC / RIGHT-ARC 系統（04） |
| Attention | 注意力機制 | 以 query 對 values 做加權平均（06、07） |
| Autoregressive | 自迴歸 | 依序以先前輸出預測下一個（05、07） |
| Backpropagation | 反向傳播 | 依反拓撲順序套用鏈鎖律計算梯度（03） |
| BPTT (Backpropagation Through Time) | 時間反向傳播 | 在時間展開的 RNN 上做反向傳播（05） |
| Beam Search | 集束搜尋 | 每步保留 k 個最佳候選的解碼法（06） |
| Benchmark | 基準測試 | 標準化評估資料集與指標（11） |
| BLEU | — | 機器翻譯的 n-gram 精確率指標（06、11） |
| BPE (Byte-Pair Encoding) | 位元組對編碼 | 反覆合併最常見相鄰對的子詞演算法（14） |
| Bradley–Terry Model | Bradley–Terry 模型 | 以分數差的 sigmoid 建模兩兩偏好（09、11） |
| Causal Mask | 因果遮罩 | 遮住未來位置的注意力（07） |
| Chain-of-Thought (CoT) | 思維鏈 | 讓模型逐步寫出推理過程（10、13） |
| Co-occurrence Matrix | 共現矩陣 | 詞與上下文詞共同出現次數（02） |
| Constituency Parsing | 成分句法分析 | 以片語結構樹分析句子（04） |
| Context Window | 上下文視窗 | 模型一次能處理的 token 數（07） |
| Contrastive Learning | 對比學習 | 拉近正樣本、推遠負樣本的學習方式（12） |
| Cross-attention | 交叉注意力 | Query 來自 decoder，Key/Value 來自 encoder（07） |
| Cross-entropy | 交叉熵 | $-\sum p\log q$（00） |
| Data Contamination | 資料污染 | 測試資料出現在訓練資料中（11） |
| Decoder | 解碼器 | 產生輸出序列的元件（06、07） |
| Dependency Parsing | 依存句法分析 | 找出詞與詞之間的 head→dependent 關係（04） |
| Distillation | 蒸餾 | 用大模型的輸出訓練小模型（13） |
| Distributional Semantics | 分布語意 | 以上下文定義詞義（01） |
| DPO (Direct Preference Optimization) | 直接偏好最佳化 | 不需 RL 的偏好學習方法（09） |
| Dropout | 隨機失活 | 訓練時隨機把神經元輸出設為 0（03） |
| Embedding | 嵌入 / 嵌入向量 | 離散符號對應的稠密向量（01） |
| Encoder | 編碼器 | 把輸入轉為表示的元件（06、07） |
| Exposure Bias | 曝光偏差 | 訓練時用真實前綴、推論時用自己輸出造成的落差（05） |
| Extrinsic Evaluation | 外在評估 | 在下游真實任務上評估（02） |
| Feed-forward Network (FFN) | 前饋網路 | Transformer 中逐位置的 MLP（07） |
| Few-shot | 少樣本 | 提示中給少量範例（10） |
| Fine-tuning | 微調 | 在預訓練模型上以任務資料繼續訓練（08） |
| FlashAttention | — | 分塊計算、避免寫出 n×n 矩陣的精確注意力實作（07） |
| Gradient Clipping | 梯度裁剪 | 梯度範數過大時等比例縮小（06） |
| GRPO | 群組相對策略最佳化 | 以組內標準化獎勵作為 advantage 的 RL 演算法（13） |
| GRU (Gated Recurrent Unit) | 閘控循環單元 | LSTM 的簡化版（06） |
| Hallucination | 幻覺 | 模型產生看似合理但錯誤的內容（12） |
| In-context Learning (ICL) | 上下文學習 | 不更新參數、從提示範例學會任務（08、10） |
| Induction Head | 歸納頭 | 實作 [A][B]…[A]→[B] 複製模式的注意力電路（15） |
| Instruction Tuning | 指令微調 | 在（指令, 回應）資料上微調（09） |
| Integrated Gradients | 積分梯度 | 沿基準到輸入路徑累積梯度的歸因法（15） |
| Intrinsic Evaluation | 內在評估 | 在特定子任務上評估（02） |
| KL Divergence | KL 散度 | 兩分布差異的度量（00、09） |
| KV Cache | 鍵值快取 | 生成時快取過去 token 的 K、V（07） |
| Language Model (LM) | 語言模型 | 預測下一個詞的機率分布（05） |
| Layer Normalization | 層正規化 | 對單一向量的特徵維度做正規化（07） |
| LLM-as-a-Judge | LLM 評審 | 用 LLM 評估其他模型的輸出（11） |
| LoRA | 低秩適配 | 以低秩矩陣乘積參數化權重更新（10） |
| LSTM | 長短期記憶 | 具細胞狀態與閘門的 RNN（06） |
| Masked Language Modeling (MLM) | 遮罩語言模型 | 預測被遮掉的詞（BERT）（08） |
| Maximum Likelihood Estimation | 最大概似估計 | 找使資料機率最大的參數（00） |
| Multi-head Attention | 多頭注意力 | 多組平行的注意力（07） |
| Named Entity Recognition (NER) | 命名實體辨識 | 標出人名、地名等實體（02、03） |
| Negative Sampling | 負採樣 | 以少量負樣本取代完整 softmax（01） |
| One-hot Vector | 獨熱向量 | 只有一個位置為 1 的向量（01） |
| Out-of-vocabulary (OOV) | 未登錄詞 | 不在詞彙表中的詞（14） |
| Overfitting | 過擬合 | 在訓練集表現好、泛化差（03、16） |
| PEFT | 參數高效微調 | 只訓練少量參數的微調方法（10） |
| Perplexity | 困惑度 | exp(平均負對數概似)（00、05） |
| PMI (Pointwise Mutual Information) | 點互資訊 | $\log\frac{P(w,c)}{P(w)P(c)}$（02） |
| Positional Encoding | 位置編碼 | 為注意力加入順序資訊（07） |
| Post-training | 後訓練 | 預訓練之後的 SFT、偏好最佳化、RL（09） |
| Pretraining | 預訓練 | 在大量無標註資料上自監督學習（08） |
| Probing | 探針 | 以簡單分類器檢測表示中的資訊（15） |
| Process Reward Model (PRM) | 過程獎勵模型 | 對每個推理步驟評分（13） |
| Prompt Injection | 提示注入 | 在輸入資料中夾帶惡意指令（12） |
| RAG (Retrieval-Augmented Generation) | 檢索增強生成 | 先檢索文件再生成（12） |
| Recurrent Neural Network (RNN) | 循環神經網路 | 重複使用權重、維護隱藏狀態（05） |
| Residual Connection | 殘差連接 | $x + F(x)$（06、07） |
| Reward Hacking | 獎勵駭客 | 模型利用獎勵模型漏洞（09） |
| Reward Model | 獎勵模型 | 預測人類偏好分數的模型（09） |
| RLHF | 基於人類回饋的強化學習 | 以人類偏好訓練獎勵模型再做 RL（09） |
| RoPE (Rotary Position Embedding) | 旋轉位置編碼 | 以旋轉編碼相對位置（07） |
| Scaling Laws | 規模定律 | 損失與參數、資料、計算量的冪律關係（08） |
| Self-attention | 自注意力 | Q、K、V 皆來自同一序列的注意力（07） |
| Self-consistency | 自我一致性 | 多條推理路徑多數決（13） |
| Seq2Seq | 序列到序列 | Encoder–Decoder 架構（06） |
| SFT (Supervised Fine-tuning) | 監督式微調 | 以示範資料做 LM 損失微調（09） |
| Skip-gram | 跳字模型 | 以中心詞預測上下文詞（01） |
| Softmax | — | 把 logits 轉成機率分布（00） |
| Sparse Autoencoder (SAE) | 稀疏自編碼器 | 把激活分解成稀疏、可解釋特徵（15） |
| Speculative Decoding | 推測解碼 | 草稿模型猜、大模型驗證的加速法（13） |
| Subword | 子詞 | 介於字元與詞之間的單位（14） |
| Superposition | 疊加 | 以少量維度表示大量稀疏特徵（15） |
| Teacher Forcing | 教師強制 | 訓練時以真實前一詞作為輸入（05） |
| Test-time Compute | 測試時計算 | 推論時投入更多計算以提升表現（13） |
| Token | 詞元 / token | 模型處理的基本單位（14） |
| Tokenization | 斷詞 / 分詞 / 詞元化 | 把文字切成 token（14） |
| Transformer | — | 以自注意力為核心的架構（07） |
| Vanishing Gradient | 梯度消失 | 梯度在反向傳播中指數衰減（06） |
| Word Analogy | 詞類比 | a:b :: c:? 的向量運算（01、02） |
| Word Vector / Word Embedding | 詞向量 / 詞嵌入 | 詞的稠密向量表示（01） |
| Zero-shot | 零樣本 | 不給範例直接做任務（08、10） |
