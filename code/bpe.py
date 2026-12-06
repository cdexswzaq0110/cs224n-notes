"""第 14 章：Byte-Pair Encoding（BPE）最小實作。

重現筆記中 low / lower / newest / widest 的手算範例。

執行：python bpe.py
"""
from collections import Counter


def get_pair_counts(vocab):
    """vocab: {tuple(symbols): freq}。回傳相鄰對的頻率（依首次出現順序）。"""
    pairs = Counter()
    for word, freq in vocab.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge_vocab(pair, vocab):
    a, b = pair
    new_vocab = {}
    for word, freq in vocab.items():
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(word[i])
                i += 1
        new_vocab[tuple(out)] = freq
    return new_vocab


def train_bpe(word_freqs, num_merges, verbose=True):
    vocab = {tuple(w) + ("_",): f for w, f in word_freqs.items()}
    merges = []
    for step in range(1, num_merges + 1):
        pairs = get_pair_counts(vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)   # 平手時取最先出現的
        merges.append(best)
        vocab = merge_vocab(best, vocab)
        if verbose:
            print(f"第 {step} 輪：合併 {best[0]!r} + {best[1]!r}（頻率 {pairs[best]}）")
    return merges, vocab


def encode(word, merges):
    symbols = list(word) + ["_"]
    for a, b in merges:                     # 依學到的順序套用
        i, out = 0, []
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        symbols = out
    return symbols


if __name__ == "__main__":
    corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
    merges, vocab = train_bpe(corpus, num_merges=6)
    print("最終切分：")
    for w, f in vocab.items():
        print(f"  {' '.join(w)} : {f}")
    print("encode('lowest') =", encode("lowest", merges[:5]))
