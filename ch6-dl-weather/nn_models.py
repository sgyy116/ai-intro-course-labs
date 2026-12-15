"""纯 NumPy 从零实现 MLP 与 Elman RNN（含反向传播 BP/BPTT、梯度裁剪与 Adam 优化器）。"""

from __future__ import annotations

import numpy as np


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 0.003, weight_decay: float = 0.0) -> None:
        self.params = params
        self.lr = lr
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray], clip_norm: float = 5.0) -> None:
        total_sq = sum(float(np.sum(g * g)) for g in grads)
        total_norm = np.sqrt(total_sq)
        scale = min(1.0, clip_norm / (total_norm + 1e-12))
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g_adj = g * scale + self.weight_decay * p
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g_adj
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g_adj * g_adj)
            m_hat = self.m[i] / (1.0 - b1**self.t)
            v_hat = self.v[i] / (1.0 - b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


class WeatherMLP:
    """可配置多隐层全连接网络（ReLU 或 Tanh 激活 + 线性回归输出）。"""

    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...], out_dim: int, act: str = "relu", seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.act = act
        dims = [in_dim, *hidden_dims, out_dim]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for i in range(len(dims) - 1):
            gain = np.sqrt(2.0 / dims[i]) if (act == "relu" and i < len(dims) - 2) else np.sqrt(1.0 / dims[i])
            self.weights.append(rng.normal(0.0, gain, size=(dims[i], dims[i + 1])))
            self.biases.append(np.zeros((1, dims[i + 1])))

    def params(self) -> list[np.ndarray]:
        out = []
        for w, b in zip(self.weights, self.biases):
            out.extend([w, b])
        return out

    def forward(self, x: np.ndarray):
        zs, acts = [], [x]
        cur = x
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = cur @ w + b
            zs.append(z)
            if i < len(self.weights) - 1:
                cur = np.maximum(0.0, z) if self.act == "relu" else np.tanh(z)
            else:
                cur = z
            acts.append(cur)
        return cur, (zs, acts)

    def backward(self, y_true: np.ndarray, cache) -> tuple[float, list[np.ndarray]]:
        zs, acts = cache
        pred = acts[-1]
        n = y_true.shape[0]
        diff = pred - y_true
        loss = float(np.mean(diff * diff))
        grad = (2.0 / (n * y_true.shape[1])) * diff

        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)
        for i in range(len(self.weights) - 1, -1, -1):
            grads_w[i] = acts[i].T @ grad
            grads_b[i] = np.sum(grad, axis=0, keepdims=True)
            if i > 0:
                grad = grad @ self.weights[i].T
                z_prev = zs[i - 1]
                if self.act == "relu":
                    grad = grad * (z_prev > 0.0)
                else:
                    a_prev = acts[i]
                    grad = grad * (1.0 - a_prev * a_prev)

        flat_grads = []
        for gw, gb in zip(grads_w, grads_b):
            flat_grads.extend([gw, gb])
        return loss, flat_grads

    def predict(self, x: np.ndarray) -> np.ndarray:
        out, _ = self.forward(x)
        return out


class WeatherElmanRNN:
    """Elman RNN：h[t] = tanh(x[t] @ Wx + h[t-1] @ Wh + bh)，取末步状态线性回归。"""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.hidden_dim = hidden_dim
        self.Wx = rng.normal(0.0, np.sqrt(1.0 / in_dim), size=(in_dim, hidden_dim))
        self.Wh = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, hidden_dim))
        self.bh = np.zeros((1, hidden_dim))
        self.Wy = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, out_dim))
        self.by = np.zeros((1, out_dim))

    def params(self) -> list[np.ndarray]:
        return [self.Wx, self.Wh, self.bh, self.Wy, self.by]

    def forward(self, x: np.ndarray):
        # x shape: [batch, seq_len, in_dim]
        bsz, steps, _ = x.shape
        hs = [np.zeros((bsz, self.hidden_dim))]
        for t in range(steps):
            h_next = np.tanh(x[:, t, :] @ self.Wx + hs[-1] @ self.Wh + self.bh)
            hs.append(h_next)
        pred = hs[-1] @ self.Wy + self.by
        return pred, (x, hs)

    def backward(self, y_true: np.ndarray, cache) -> tuple[float, list[np.ndarray]]:
        x, hs = cache
        pred = hs[-1] @ self.Wy + self.by
        bsz, steps, _ = x.shape
        diff = pred - y_true
        loss = float(np.mean(diff * diff))
        d_pred = (2.0 / (bsz * y_true.shape[1])) * diff

        dWy = hs[-1].T @ d_pred
        dby = np.sum(d_pred, axis=0, keepdims=True)
        dh = d_pred @ self.Wy.T

        dWx = np.zeros_like(self.Wx)
        dWh = np.zeros_like(self.Wh)
        dbh = np.zeros_like(self.bh)
        for t in range(steps - 1, -1, -1):
            dtanh = dh * (1.0 - hs[t + 1] * hs[t + 1])
            dWx += x[:, t, :].T @ dtanh
            dWh += hs[t].T @ dtanh
            dbh += np.sum(dtanh, axis=0, keepdims=True)
            dh = dtanh @ self.Wh.T

        return loss, [dWx, dWh, dbh, dWy, dby]

    def predict(self, x: np.ndarray) -> np.ndarray:
        out, _ = self.forward(x)
        return out
