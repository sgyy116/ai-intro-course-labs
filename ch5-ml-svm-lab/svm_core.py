"""从零实现基于简化 SMO 算法的支持向量机（线性核与 RBF 核）及 KNN 基线。"""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import Dict, List, Sequence, Tuple


def kernel(x: Sequence[float], z: Sequence[float], kind: str = "rbf", gamma: float = 3.0) -> float:
    if kind == "linear":
        return sum(a * b for a, b in zip(x, z))
    sq = sum((a - b) ** 2 for a, b in zip(x, z))
    return math.exp(-gamma * sq)


def fit_svm(
    x: List[Tuple[float, float]],
    y: List[int],
    kind: str = "rbf",
    c: float = 2.0,
    gamma: float = 3.0,
    max_sweeps: int = 180,
) -> dict:
    """简化 SMO 训练：每次成对更新 alpha_i 与 alpha_j，保持 sum(alpha_i * y_i) = 0。"""
    t0 = time.perf_counter()
    n = len(x)
    gram = [[kernel(a, b, kind, gamma) for b in x] for a in x]
    alpha = [0.0] * n
    b = 0.0
    quiet = 0
    sweeps_run = 0

    for sweep in range(max_sweeps):
        sweeps_run = sweep + 1
        changed = 0
        for i in range(n):
            scores = [
                sum(a * lbl * k for a, lbl, k in zip(alpha, y, row)) + b
                for row in gram
            ]
            ei = scores[i] - y[i]
            if not ((y[i] * ei < -0.001 and alpha[i] < c) or (y[i] * ei > 0.001 and alpha[i] > 0.0)):
                continue

            options = sorted(
                (j for j in range(n) if j != i),
                key=lambda j: -abs(ei - (scores[j] - y[j])),
            )
            for j in options:
                ej = scores[j] - y[j]
                ai, aj = alpha[i], alpha[j]
                if y[i] == y[j]:
                    low, high = max(0.0, ai + aj - c), min(c, ai + aj)
                else:
                    low, high = max(0.0, aj - ai), min(c, c + aj - ai)
                eta = gram[i][i] + gram[j][j] - 2.0 * gram[i][j]
                if high - low < 1e-8 or eta < 1e-12:
                    continue

                new_j = max(low, min(high, aj + y[j] * (ei - ej) / eta))
                if abs(new_j - aj) < 1e-6:
                    continue
                new_i = ai + y[i] * y[j] * (aj - new_j)

                di, dj = new_i - ai, new_j - aj
                bi = b - ei - y[i] * di * gram[i][i] - y[j] * dj * gram[i][j]
                bj = b - ej - y[i] * di * gram[i][j] - y[j] * dj * gram[j][j]
                if 0.0 < new_i < c:
                    b = bi
                elif 0.0 < new_j < c:
                    b = bj
                else:
                    b = 0.5 * (bi + bj)

                alpha[i], alpha[j] = new_i, new_j
                changed += 1
                break

        quiet = quiet + 1 if changed == 0 else 0
        if quiet >= 3:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    support = [
        {
            "index": idx,
            "point": pt,
            "label": lbl,
            "alpha": a,
            "weight": a * lbl,
        }
        for idx, (pt, a, lbl) in enumerate(zip(x, alpha, y))
        if a > 1e-6
    ]
    return {
        "kind": kind,
        "c": c,
        "gamma": gamma,
        "b": b,
        "sweeps": sweeps_run,
        "converged": sweeps_run < max_sweeps,
        "support": support,
        "n_train": n,
        "train_ms": round(elapsed_ms, 2),
    }


def svm_score_detail(model: dict, query: Sequence[float]) -> Tuple[float, List[dict]]:
    contribs = []
    total = model["b"]
    for sv in model["support"]:
        k_val = kernel(sv["point"], query, model["kind"], model["gamma"])
        c_val = sv["weight"] * k_val
        total += c_val
        contribs.append(
            {
                "index": sv["index"],
                "point": sv["point"],
                "label": sv["label"],
                "alpha": sv["alpha"],
                "k": k_val,
                "contrib": c_val,
            }
        )
    contribs.sort(key=lambda item: -abs(item["contrib"]))
    return total, contribs


def svm_predict(model: dict, query: Sequence[float]) -> int:
    score, _ = svm_score_detail(model, query)
    return 1 if score >= 0.0 else -1


def evaluate_classifier(points: List[Tuple[float, float]], labels: List[int], pred_fn) -> dict:
    tp = tn = fp = fn = 0
    for pt, y in zip(points, labels):
        p = pred_fn(pt)
        if y == 1 and p == 1:
            tp += 1
        elif y == -1 and p == -1:
            tn += 1
        elif y == -1 and p == 1:
            fp += 1
        else:
            fn += 1
    total = len(labels)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "correct": tp + tn,
        "total": total,
        "matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
    }


def knn_predict(
    points: List[Tuple[float, float]],
    labels: List[int],
    query: Sequence[float],
    k: int = 3,
) -> int:
    neighbors = sorted(
        (sum((a - b) ** 2 for a, b in zip(pt, query)), i)
        for i, pt in enumerate(points)
    )[:k]
    votes = Counter(labels[i] for _, i in neighbors)
    return max((labels[i] for _, i in neighbors), key=votes.get)
