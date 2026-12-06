"""數值梯度檢查（gradient check）工具。

用中央差分 (f(x+h) - f(x-h)) / 2h 估計梯度，與解析梯度比較相對誤差。
相對誤差 < 1e-7 通常代表正確；> 1e-3 幾乎一定有 bug。

執行：python gradcheck.py
"""
import numpy as np


def gradcheck(f, x, analytic_grad, h=1e-5, verbose=True):
    """f: 輸入 x（會被原地修改後還原），回傳純量。analytic_grad 與 x 同形。"""
    num_grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        ix = it.multi_index
        old = x[ix]
        x[ix] = old + h
        fp = f(x)
        x[ix] = old - h
        fm = f(x)
        x[ix] = old
        num_grad[ix] = (fp - fm) / (2 * h)
        it.iternext()
    rel_err = np.abs(num_grad - analytic_grad) / np.maximum(
        1e-8, np.abs(num_grad) + np.abs(analytic_grad)
    )
    max_err = rel_err.max()
    if verbose:
        print(f"  最大相對誤差 = {max_err:.2e}")
    return max_err


def two_layer_net(X, y, W1, b1, W2, b2):
    """第 03 章的兩層 ReLU 網路 + softmax 交叉熵，回傳 loss 與梯度。"""
    N = X.shape[0]
    z1 = X @ W1 + b1
    h1 = np.maximum(0, z1)
    logits = h1 @ W2 + b2
    logits = logits - logits.max(1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y]).mean()

    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1
    dlogits /= N
    dW2 = h1.T @ dlogits
    db2 = dlogits.sum(0)
    dh1 = dlogits @ W2.T
    dz1 = dh1 * (z1 > 0)
    dW1 = X.T @ dz1
    db1 = dz1.sum(0)
    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, D, H, C = 5, 4, 6, 3
    X = rng.standard_normal((N, D))
    y = rng.integers(0, C, size=N)
    params = {
        "W1": rng.standard_normal((D, H)) * 0.5,
        "b1": rng.standard_normal(H) * 0.1,
        "W2": rng.standard_normal((H, C)) * 0.5,
        "b2": rng.standard_normal(C) * 0.1,
    }
    _, grads = two_layer_net(X, y, **params)
    ok = True
    for name in params:
        print(f"檢查 {name}:")

        def f(_):
            return two_layer_net(X, y, **params)[0]

        err = gradcheck(f, params[name], grads[name])
        ok &= err < 1e-6
    print("✅ 全部通過" if ok else "❌ 有梯度錯誤")
