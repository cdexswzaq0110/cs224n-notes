"""第 01 章：word2vec Skip-gram 的 naive softmax 與 negative sampling（NumPy 版）。

包含：
  1. 兩種損失與其解析梯度
  2. 數值梯度檢查
  3. 在一個極小的玩具語料上訓練，觀察詞向量相似度

執行：python word2vec_numpy.py
"""
import numpy as np

from gradcheck import gradcheck


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def naive_softmax_loss_and_gradient(v_c, o, U):
    """v_c: (d,) 中心詞向量；o: 上下文詞索引；U: (|V|, d) 上下文向量（每列一個詞）。"""
    y_hat = softmax(U @ v_c)
    loss = -np.log(y_hat[o])
    delta = y_hat.copy()
    delta[o] -= 1.0                      # ŷ - y
    grad_v_c = U.T @ delta               # U(ŷ - y)
    grad_U = np.outer(delta, v_c)        # (ŷ - y) v_cᵀ
    return loss, grad_v_c, grad_U


def neg_sampling_loss_and_gradient(v_c, o, U, neg_ids):
    """neg_ids: K 個負樣本索引（可重複）。"""
    u_o = U[o]
    s_o = sigmoid(u_o @ v_c)
    s_k = sigmoid(-U[neg_ids] @ v_c)
    loss = -np.log(s_o) - np.log(s_k).sum()
    grad_v_c = -(1 - s_o) * u_o + ((1 - s_k)[:, None] * U[neg_ids]).sum(0)
    grad_U = np.zeros_like(U)
    grad_U[o] += -(1 - s_o) * v_c
    np.add.at(grad_U, neg_ids, (1 - s_k)[:, None] * v_c)   # 重複索引需累加
    return loss, grad_v_c, grad_U


def check_gradients():
    rng = np.random.default_rng(1)
    V, d = 7, 5
    v_c = rng.standard_normal(d)
    U = rng.standard_normal((V, d))
    o = 2
    neg = np.array([4, 5, 4, 6])         # 故意放入重複的 4

    print("[naive softmax]")
    _, g_v, g_U = naive_softmax_loss_and_gradient(v_c, o, U)
    gradcheck(lambda x: naive_softmax_loss_and_gradient(x, o, U)[0], v_c, g_v)
    gradcheck(lambda x: naive_softmax_loss_and_gradient(v_c, o, x)[0], U, g_U)

    print("[negative sampling]")
    _, g_v, g_U = neg_sampling_loss_and_gradient(v_c, o, U, neg)
    gradcheck(lambda x: neg_sampling_loss_and_gradient(x, o, U, neg)[0], v_c, g_v)
    gradcheck(lambda x: neg_sampling_loss_and_gradient(v_c, o, x, neg)[0], U, g_U)


def train_toy(epochs=300, d=10, window=2, K=5, lr=0.05, seed=0):
    corpus = (
        "貓 喜歡 吃 魚 。 狗 喜歡 吃 肉 。 貓 和 狗 都是 動物 。 "
        "我 喜歡 吃 蘋果 。 我 喜歡 吃 香蕉 。 蘋果 和 香蕉 都是 水果 。"
    ).split()
    vocab = sorted(set(corpus))
    w2i = {w: i for i, w in enumerate(vocab)}
    ids = np.array([w2i[w] for w in corpus])
    counts = np.bincount(ids, minlength=len(vocab)).astype(float)
    p_neg = counts ** 0.75
    p_neg /= p_neg.sum()

    rng = np.random.default_rng(seed)
    Vc = (rng.random((len(vocab), d)) - 0.5) / d     # 中心詞向量
    Uo = np.zeros((len(vocab), d))                   # 上下文詞向量
    for ep in range(epochs):
        total = 0.0
        for t in range(len(ids)):
            c = ids[t]
            for j in range(max(0, t - window), min(len(ids), t + window + 1)):
                if j == t:
                    continue
                neg = rng.choice(len(vocab), size=K, p=p_neg)
                loss, g_v, g_U = neg_sampling_loss_and_gradient(Vc[c], ids[j], Uo, neg)
                Vc[c] -= lr * g_v
                Uo -= lr * g_U
                total += loss
        if ep % 100 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:3d}  平均 loss = {total / len(ids):.3f}")

    E = Vc + Uo
    E /= np.linalg.norm(E, axis=1, keepdims=True)

    def most_similar(w, k=3):
        sims = E @ E[w2i[w]]
        order = [i for i in np.argsort(-sims) if vocab[i] != w][:k]
        return [(vocab[i], round(float(sims[i]), 2)) for i in order]

    for w in ["貓", "蘋果", "喜歡"]:
        print(f"  與「{w}」最相似：{most_similar(w)}")


if __name__ == "__main__":
    check_gradients()
    print("[玩具語料訓練]")
    train_toy()
