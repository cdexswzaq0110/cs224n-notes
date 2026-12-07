# 14 Tokenization 與多語言

> 對應講次：W26 Lecture 14 客座「Tokenization and Multilinguality」（Julie Kallini）
> 核心論文：Sennrich et al. (2016) *Neural Machine Translation of Rare Words with Subword Units*（BPE）；Conneau et al. (2020) *Unsupervised Cross-lingual Representation Learning at Scale*（XLM-R）；Ahia et al. (2023) *Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models*
> 教科書：Jurafsky & Martin Ch. 2

## 學習目標

- 理解為何需要 subword tokenization，以及詞級 / 字元級的缺點
- **手動執行 BPE 演算法**，並了解 WordPiece、Unigram LM、Byte-level BPE
- 理解中文等無空白語言的斷詞挑戰
- 了解多語言模型（mBERT、XLM-R）與「多語言詛咒」
- 理解 tokenization 造成的**跨語言成本不公平**

---

## 1. 為什麼 Tokenization 重要？

Tokenization 是把原始文字切成模型處理的基本單位（token）的步驟。它影響：
- **模型能力**：算術、拼字、韻律等問題常源自 tokenization（例如 "strawberry 有幾個 r？"）
- **效率**：同樣的文字切成越多 token，計算與記憶體成本越高、有效上下文越短
- **公平性**：不同語言被切成不同數量的 token → 價格、速度、表現都不同

> Karpathy 的名言：很多 LLM 的怪異行為，追根究柢都是 tokenization 的問題。

---

## 2. 三種粒度

### 2.1 詞級（Word-level）

把每個詞（以空白切分）當作一個 token，詞彙表固定（如 50K）。

**問題**：
- **未登錄詞（OOV, out-of-vocabulary）**：新詞、拼字錯誤、變形全部變成 `<UNK>`
  ```
  taaaaasty → <UNK>
  laern（拼錯）→ <UNK>
  Transformerify → <UNK>
  ```
- **形態豐富的語言**：如芬蘭語、土耳其語、斯瓦希里語，一個動詞可能有上百種變化形式，每個都要獨立的向量
- 沒有空白的語言（中文、日文、泰文）需要另外斷詞

### 2.2 字元級（Character-level）

每個字元一個 token。
- ✅ 沒有 OOV、詞彙表很小
- ❌ 序列變得非常長（英文約為詞級的 5 倍）→ Transformer 的 $O(n^2)$ 成本暴增
- ❌ 單一字元的語意很少，模型需要更多層才能組合出意義

### 2.3 Subword（子詞）⭐ 現代標準

介於兩者之間：常見詞保持完整，罕見詞拆成有意義的片段：

```
"unbelievably" → ["un", "believ", "ably"]
"Transformerify" → ["Transform", "er", "ify"]
"taaaaasty" → ["ta", "aaa", "asty"]
```

---

## 3. Byte-Pair Encoding（BPE）

### 3.1 演算法（Sennrich et al. 2016，源自 1994 年的資料壓縮演算法）

**訓練（學習合併規則）**：
1. 初始詞彙表 = 所有字元（加上詞尾標記，如 `_` 或 `</w>`）
2. 統計語料中所有**相鄰 token 對**的出現頻率
3. 把**最常見的一對**合併成新 token，加入詞彙表，記錄這條合併規則
4. 重複步驟 2–3，直到詞彙表達到目標大小（如 32K、50K、100K+）

**編碼（套用到新文字）**：依照學到的合併規則**順序**，對新詞反覆合併。

### 3.2 手動範例

語料（詞 : 頻率）：

```
low: 5    lower: 2    newest: 6    widest: 3
```

初始切分（`_` 表示詞尾）：

```
l o w _ : 5
l o w e r _ : 2
n e w e s t _ : 6
w i d e s t _ : 3
```

**第 1 輪**：統計相鄰對頻率

| 對 | 頻率 |
|---|---|
| e s | 6 + 3 = 9 |
| s t | 6 + 3 = 9 |
| t _ | 6 + 3 = 9 |
| w e | 2 + 6 = 8 |
| l o | 5 + 2 = 7 |
| o w | 5 + 2 = 7 |
| … | … |

選 `e s`（平手時取第一個）→ 合併成 `es`：

```
n e w es t _ : 6
w i d es t _ : 3
```

**第 2 輪**：`es t` 頻率 9 → 合併成 `est`
**第 3 輪**：`est _` 頻率 9 → 合併成 `est_`
**第 4 輪**：`l o` 頻率 7 → `lo`
**第 5 輪**：`lo w` 頻率 7 → `low`
……

學到的合併規則（依序）：`e s → es`、`es t → est`、`est _ → est_`、`l o → lo`、`lo w → low`、…

對新詞 "lowest" 編碼：`l o w e s t _` → `l o w es t _` → `l o w est _` → `l o w est_` → `lo w est_` → `low est_` ✅

完整可執行版本見 [`code/bpe.py`](../code/bpe.py)。

### 3.3 Byte-level BPE（GPT-2 以後）

- 在 **UTF-8 位元組**上做 BPE，而非 Unicode 字元
- 基本詞彙只有 256 個位元組 → **絕對不會有 OOV**（任何文字、emoji、程式碼都能表示）
- GPT-2 詞彙表 50,257；GPT-4 的 cl100k 約 100K；GPT-4o 的 o200k 約 200K；LLaMA 3 約 128K
- **Pre-tokenization**：先用 regex 把文字切成詞、數字、標點、空白等片段，BPE 不會跨片段合併（避免 "dog." "dog!" "dog?" 各自成為 token）

### 3.4 其他 Subword 演算法

| 演算法 | 選擇合併/保留的準則 | 使用模型 |
|---|---|---|
| **BPE** | 合併**頻率**最高的相鄰對 | GPT 系列、LLaMA、RoBERTa |
| **WordPiece** | 合併使語料**概似增加最多**的對： $\frac{\text{freq}(ab)}{\text{freq}(a)\thinspace\text{freq}(b)}$；非詞首片段加 `##` 前綴 | BERT、DistilBERT |
| **Unigram LM** | 從大詞彙表開始，**逐步刪除**對概似影響最小的 token；可產生多種切分並取樣（subword regularization） | T5、ALBERT、XLNet（透過 SentencePiece） |

**SentencePiece**（Kudo & Richardson 2018）：把空白也當作一般字元（用 `▁` 表示），直接在原始文字上訓練，**不需要預先斷詞**——對中文、日文等語言特別方便。支援 BPE 與 Unigram。

```python
import sentencepiece as spm
spm.SentencePieceTrainer.train(input="corpus.txt", model_prefix="zh_sp",
                               vocab_size=16000, model_type="bpe",
                               character_coverage=0.9995)   # 中文建議 0.9995
sp = spm.SentencePieceProcessor(model_file="zh_sp.model")
sp.encode("自然語言處理很有趣", out_type=str)   # 例：['▁自然', '語言', '處理', '很', '有趣']
```

---

## 4. 中文的 Tokenization

### 4.1 中文斷詞（Word Segmentation）

中文沒有空白分隔詞，傳統 NLP 需要先斷詞：

```
「研究生命的起源」
→ 研究 / 生命 / 的 / 起源   ✅
→ 研究生 / 命 / 的 / 起源   ❌
```

工具：jieba、CKIP Tagger / CkipTransformers（中研院，適合繁體中文）、HanLP、pkuseg。

### 4.2 LLM 中的中文

- BERT-Chinese 以**字**為單位（每個中文字一個 token）
- 現代多語言 BPE tokenizer 中，常見中文詞可能被合併成一個 token，罕見字可能被拆成**多個位元組 token**（一個中文字在 UTF-8 中是 3 個位元組）
- 繁體中文在許多 tokenizer 中的壓縮率比簡體中文差（訓練語料中繁體較少）——這是台灣開發繁中 LLM（如 TAIDE、Breeze、TAME）時會擴充詞彙表的原因之一

---

## 5. Tokenization 的問題與怪異現象

1. **數字切分不一致**：「1234」可能切成 `["123", "4"]`，「1235」切成 `["12", "35"]` → 算術困難。LLaMA 等把每個數字切成單一位數來改善
2. **拼字與字元層級任務**：模型看不到 token 內部的字元
3. **前導空白**：「hello」與「 hello」是不同 token
4. **Glitch tokens**：在 tokenizer 訓練語料中常見、但在模型訓練語料中罕見的 token（如 GPT-2/3 的 " SolidGoldMagikarp"），其嵌入幾乎沒被訓練，會導致怪異行為
5. **程式碼中的空白**：Python 縮排很浪費 token（GPT-4 的 tokenizer 把多個空白合併改善了這點）

---

## 6. 多語言模型

### 6.1 mBERT 與 XLM-R

- **mBERT**：在 104 種語言的 Wikipedia 上訓練的 BERT，共享詞彙表與參數
- **XLM-R**（Conneau et al. 2020）：在 **100 種語言、2.5TB 的 CommonCrawl** 上訓練的 RoBERTa，詞彙表 250K（SentencePiece）

**令人驚訝的發現：零樣本跨語言遷移（zero-shot cross-lingual transfer）**
- 只用**英文**標註資料微調，模型就能在**其他語言**上完成同一任務
- 即使預訓練時**沒有任何平行語料**（沒有翻譯對）
- 原因：共享的子詞（數字、專有名詞）、共享的參數迫使模型學到跨語言的共同表示

### 6.2 多語言詛咒（Curse of Multilinguality）

XLM-R 論文的發現：
- 固定模型容量下，**增加語言數量**起初會提升低資源語言的表現（正向遷移）
- 超過某個點後，**所有語言的表現都下降**——每個語言分到的容量變少
- 解法：增加模型容量、語言特定的模組（adapter、MoE）

### 6.3 資料不平衡與取樣

高資源語言（英文）資料量可能是低資源語言的數千倍。訓練時以**溫度取樣**平衡：

$$
q_i = \frac{p_i^\alpha}{\sum_j p_j^\alpha}, \quad p_i = \frac{n_i}{\sum_k n_k}, \quad \alpha \lt  1\ (\text{如 } 0.3)
$$

$\alpha \lt  1$ 提高低資源語言的取樣比例（又是類似 word2vec 3/4 次方的想法！）。

---

## 7. 跨語言成本的不公平（Ahia et al. 2023）

商業 LLM API **按 token 計費**，但同樣意思的文字，不同語言切出的 token 數差異很大：

- 以英文為基準，許多非拉丁文字語言（如緬甸語、藏語、部分印度語系語言）需要**數倍以上**的 token
- 後果：
  1. **更貴**：同樣的內容要付更多錢
  2. **更慢**：生成更多 token
  3. **上下文更短**：同樣的上下文視窗能放的內容更少
  4. **表現更差**：few-shot 能放的範例更少
- 而這些語言的使用者往往來自經濟資源較少的地區——**雙重不公平**

**改善方向**：更平衡的 tokenizer 訓練語料、更大的詞彙表、語言特定的詞彙擴充、無 tokenizer 的位元組級模型（ByT5、MEGABYTE、Byte Latent Transformer）。

---

## 重點整理

- 詞級：OOV 問題；字元級：序列太長；**subword** 是平衡點
- **BPE**：反覆合併最常見的相鄰對；編碼時依序套用合併規則
- **Byte-level BPE**：在 UTF-8 位元組上操作，永遠沒有 OOV；需 pre-tokenization
- WordPiece（BERT）、Unigram LM（T5）、SentencePiece（不需預先斷詞）
- 中文：傳統需斷詞；LLM 中常用字/詞混合，繁體中文壓縮率常較差
- 多語言模型：零樣本跨語言遷移；多語言詛咒；溫度取樣平衡資料
- Tokenization 造成跨語言的成本與表現不公平

## 自我檢測

1. 在第 3.2 節的範例中，繼續做 BPE，第 6 輪會合併哪一對？
2. Byte-level BPE 為什麼不會有 OOV？代價是什麼？
3. 為什麼 LLM 不擅長回答「strawberry 有幾個 r」？
4. 什麼是多語言詛咒？如何緩解？
5. 為什麼同一段話翻譯成不同語言後，API 費用可能差好幾倍？

<details>
<summary>參考答案</summary>

1. 第 5 輪後各詞為：`low _`(5)、`low e r _`(2)、`n e w est_`(6)、`w i d est_`(3)。相鄰對頻率：`n e`=6、`e w`=6、`w est_`=6、`low _`=5、`w i`=3、`i d`=3、`d est_`=3、`low e`=2、`e r`=2、`r _`=2。最高為 6，有三對平手（`n e`、`e w`、`w est_`），依平手規則選第一個出現的 `n e`（實作上平手規則會影響結果）。
2. 基本詞彙包含全部 256 個位元組值，任何 UTF-8 文字都能分解成位元組序列。代價：罕見字元（如罕用中文字、某些文字系統）會被拆成多個位元組 token，序列變長、每個 token 語意較少。
3. "strawberry" 可能被切成 `["str", "aw", "berry"]` 之類的 token，模型看到的是 token ID，而不是逐字元序列，必須「記住」每個 token 由哪些字母組成。
4. 固定容量下語言數增加到某個程度後，各語言表現都下降，因為容量被瓜分。緩解：增大模型、語言特定模組（adapter / MoE）、調整語言取樣比例。
5. Tokenizer 主要在英文等高資源語言上訓練，這些語言的常見片段被合併成長 token；其他語言（特別是非拉丁文字）被切成較多、較短的 token，而 API 按 token 計費。

</details>

## 延伸閱讀

- Sennrich, Haddow & Birch (2016). *Neural Machine Translation of Rare Words with Subword Units*
- Kudo & Richardson (2018). *SentencePiece*
- Andrej Karpathy. *Let's build the GPT Tokenizer*（YouTube）、`minbpe`（GitHub）
- Conneau et al. (2020). *XLM-R*
- Ahia et al. (2023). *Do All Languages Cost the Same?*
- Hugging Face Tokenizers 文件與 Tokenizer Playground
