# 範例程式

所有程式只依賴 **NumPy**（`pip install numpy`），可獨立執行，並內建正確性測試。
Windows 終端機若中文顯示亂碼，請先設定 `PYTHONIOENCODING=utf-8`。

| 檔案 | 對應章節 | 內容 | 執行 |
|---|---|---|---|
| [gradcheck.py](gradcheck.py) | 00、03 | 數值梯度檢查工具 + 兩層 ReLU 網路的手寫反向傳播 | `python gradcheck.py` |
| [word2vec_numpy.py](word2vec_numpy.py) | 01 | Skip-gram 的 naive softmax 與 negative sampling（含梯度檢查、玩具語料訓練） | `python word2vec_numpy.py` |
| [bpe.py](bpe.py) | 14 | BPE 訓練與編碼，重現筆記中的手算範例 | `python bpe.py` |
| [transformer_numpy.py](transformer_numpy.py) | 07 | Decoder-only Transformer 前向傳播；驗證 causal mask、排列等變、RoPE、KV cache | `python transformer_numpy.py` |

預期輸出（節錄）：

```
$ python gradcheck.py
檢查 W1:
  最大相對誤差 = 1.46e-10
...
✅ 全部通過

$ python bpe.py
第 1 輪：合併 'e' + 's'（頻率 9）
第 2 輪：合併 'es' + 't'（頻率 9）
...
encode('lowest') = ['low', 'est_']

$ python transformer_numpy.py
1. Causal mask 正確：True
2. Self-attention 排列等變：True
3. RoPE 內積只依賴相對位置：True
4. KV cache 與完整計算等價：True
✅ 全部通過
```

## 建議練習

1. 在 `word2vec_numpy.py` 中實作 CBOW，並比較與 Skip-gram 的結果
2. 在 `transformer_numpy.py` 中把 LayerNorm 換成 RMSNorm、把 GELU FFN 換成 SwiGLU
3. 把 `transformer_numpy.py` 的 multi-head attention 改成 Grouped-Query Attention（GQA），並驗證 KV cache 的大小變化
4. 用 `bpe.py` 在一段繁體中文文字上（以字為初始單位）訓練 BPE，觀察哪些詞先被合併
