"""第 07 章：用 NumPy 實作 decoder-only Transformer 的前向傳播，並以測試驗證關鍵性質。

驗證項目：
  1. Causal mask：改變未來 token 不影響過去位置的輸出
  2. 無 mask、無位置編碼時，self-attention 對輸入排列「等變」
  3. RoPE：q_i·k_j 只依賴相對位置 j - i
  4. KV cache 逐步生成的結果與一次完整計算相同
  5. 參數量公式 ≈ 12 L d²

執行：python transformer_numpy.py
"""
import numpy as np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def layer_norm(x, gamma, beta, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * gamma + beta


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def apply_rope(x, positions):
    """x: (..., n, d)，d 為偶數；每兩個維度依位置旋轉。"""
    d = x.shape[-1]
    theta = 10000.0 ** (-np.arange(0, d, 2) / d)
    ang = positions[:, None] * theta[None, :]
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def init_params(vocab, d, n_layer, n_head, block, rng):
    s = 0.02
    p = {
        "tok": rng.standard_normal((vocab, d)) * s,
        "pos": rng.standard_normal((block, d)) * s,
        "lnf_g": np.ones(d), "lnf_b": np.zeros(d),
        "layers": [],
    }
    for _ in range(n_layer):
        p["layers"].append({
            "ln1_g": np.ones(d), "ln1_b": np.zeros(d),
            "Wqkv": rng.standard_normal((d, 3 * d)) * s, "bqkv": np.zeros(3 * d),
            "Wo": rng.standard_normal((d, d)) * s, "bo": np.zeros(d),
            "ln2_g": np.ones(d), "ln2_b": np.zeros(d),
            "W1": rng.standard_normal((d, 4 * d)) * s, "b1": np.zeros(4 * d),
            "W2": rng.standard_normal((4 * d, d)) * s, "b2": np.zeros(d),
        })
    p["n_head"] = n_head
    return p


def attention(x, L, n_head, causal=True):
    n, d = x.shape
    hs = d // n_head
    qkv = x @ L["Wqkv"] + L["bqkv"]
    q, k, v = np.split(qkv, 3, axis=-1)
    q = q.reshape(n, n_head, hs).transpose(1, 0, 2)          # (h, n, hs)
    k = k.reshape(n, n_head, hs).transpose(1, 0, 2)
    v = v.reshape(n, n_head, hs).transpose(1, 0, 2)
    att = q @ k.transpose(0, 2, 1) / np.sqrt(hs)              # (h, n, n)
    if causal:
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        att = np.where(mask, -np.inf, att)
    att = softmax(att, -1)
    y = (att @ v).transpose(1, 0, 2).reshape(n, d)
    return y @ L["Wo"] + L["bo"]


def block_forward(x, L, n_head, causal=True):
    x = x + attention(layer_norm(x, L["ln1_g"], L["ln1_b"]), L, n_head, causal)
    h = gelu(layer_norm(x, L["ln2_g"], L["ln2_b"]) @ L["W1"] + L["b1"])
    return x + h @ L["W2"] + L["b2"]


def gpt_forward(idx, p):
    n = len(idx)
    x = p["tok"][idx] + p["pos"][:n]
    for L in p["layers"]:
        x = block_forward(x, L, p["n_head"])
    x = layer_norm(x, p["lnf_g"], p["lnf_b"])
    return x @ p["tok"].T                                     # weight tying → (n, vocab)


# ---------------- KV cache（單層、單頭簡化版） ----------------
def kv_cache_generate_equivalence(rng, d=16, n=8):
    Wq, Wk, Wv = (rng.standard_normal((d, d)) for _ in range(3))
    X = rng.standard_normal((n, d))
    # 一次完整計算（causal）
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    att = Q @ K.T / np.sqrt(d)
    att = np.where(np.triu(np.ones((n, n), bool), 1), -np.inf, att)
    full = softmax(att) @ V
    # 逐步 + KV cache
    K_cache, V_cache, outs = np.zeros((0, d)), np.zeros((0, d)), []
    for t in range(n):
        x_t = X[t:t + 1]
        K_cache = np.vstack([K_cache, x_t @ Wk])
        V_cache = np.vstack([V_cache, x_t @ Wv])
        a = softmax((x_t @ Wq) @ K_cache.T / np.sqrt(d))
        outs.append(a @ V_cache)
    return np.allclose(full, np.vstack(outs))


def main():
    rng = np.random.default_rng(0)
    vocab, d, n_layer, n_head, block = 50, 32, 2, 4, 16
    p = init_params(vocab, d, n_layer, n_head, block, rng)

    # 1. causal：改變最後一個 token，前面位置的 logits 不變
    idx = rng.integers(0, vocab, size=10)
    out1 = gpt_forward(idx, p)
    idx2 = idx.copy()
    idx2[-1] = (idx2[-1] + 1) % vocab
    out2 = gpt_forward(idx2, p)
    ok1 = np.allclose(out1[:-1], out2[:-1]) and not np.allclose(out1[-1], out2[-1])
    print(f"1. Causal mask 正確：{ok1}")

    # 2. 排列等變（無 mask、無位置編碼）
    x = rng.standard_normal((6, d))
    perm = rng.permutation(6)
    L = p["layers"][0]
    y = attention(x, L, n_head, causal=False)
    y_perm = attention(x[perm], L, n_head, causal=False)
    ok2 = np.allclose(y[perm], y_perm)
    print(f"2. Self-attention 排列等變：{ok2}")

    # 3. RoPE 相對位置性質：(i, j) = (2, 5) 與 (10, 13) 的內積相同
    q, k = rng.standard_normal(d), rng.standard_normal(d)
    def rope_dot(i, j):
        qi = apply_rope(q[None, :], np.array([i], dtype=float))[0]
        kj = apply_rope(k[None, :], np.array([j], dtype=float))[0]
        return qi @ kj
    ok3 = np.isclose(rope_dot(2, 5), rope_dot(10, 13)) and not np.isclose(rope_dot(2, 5), rope_dot(2, 6))
    print(f"3. RoPE 內積只依賴相對位置：{ok3}")

    # 4. KV cache 等價
    ok4 = kv_cache_generate_equivalence(rng)
    print(f"4. KV cache 與完整計算等價：{ok4}")

    # 5. 參數量
    n_params = sum(v.size for L in p["layers"] for v in L.values())
    print(f"5. Transformer 層參數量 = {n_params:,}；12·L·d² = {12 * n_layer * d * d:,}（差異來自 bias 與 LayerNorm）")

    assert ok1 and ok2 and ok3 and ok4
    print("✅ 全部通過")


if __name__ == "__main__":
    main()
