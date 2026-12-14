"""从零实现贝叶斯网络参数估计（拉普拉斯平滑）与变量消元精确推理。"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from functools import reduce
from typing import Dict, Iterable, List, Optional, Tuple


def estimate_network(
    rows: List[dict],
    features: Iterable[str],
    labels: Iterable[str],
    alpha: float = 1.0,
) -> dict:
    """用训练集计数与拉普拉斯平滑估计 19 节点星形贝叶斯网络 CPT。"""
    if not rows or alpha <= 0:
        raise ValueError("需要非空训练集和正的平滑系数")
    features = list(features)
    labels = list(labels)
    totals = Counter(row["label"] for row in rows)
    positive = Counter(
        (row["label"], feat)
        for row in rows
        for feat in features
        if row["x"][feat] == 1
    )

    prior = {
        (label,): (totals[label] + alpha) / (len(rows) + alpha * len(labels))
        for label in labels
    }
    network = {
        "Disease": {
            "parents": (),
            "domain": tuple(labels),
            "cpt": prior,
        }
    }
    for feat in features:
        cpt: Dict[Tuple[str, int], float] = {}
        for label in labels:
            p = (positive[label, feat] + alpha) / (totals[label] + 2.0 * alpha)
            cpt[label, 0] = 1.0 - p
            cpt[label, 1] = p
        network[feat] = {
            "parents": ("Disease",),
            "domain": (0, 1),
            "cpt": cpt,
        }
    return network


def restrict(scope: Tuple[str, ...], table: dict, evidence: dict) -> Tuple[Tuple[str, ...], dict]:
    """固定观测证据取值，保留匹配行并移除已观测列。"""
    fixed = [(i, evidence[k]) for i, k in enumerate(scope) if k in evidence]
    remaining = [i for i, k in enumerate(scope) if k not in evidence]
    new_scope = tuple(scope[i] for i in remaining)
    new_table = {
        tuple(vals[i] for i in remaining): prob
        for vals, prob in table.items()
        if all(vals[i] == v for i, v in fixed)
    }
    return new_scope, new_table


def multiply(left: Tuple[Tuple[str, ...], dict], right: Tuple[Tuple[str, ...], dict]) -> Tuple[Tuple[str, ...], dict]:
    """按共享变量对齐合并两个因子并相乘。"""
    scope_a, table_a = left
    scope_b, table_b = right
    common = [(i, scope_b.index(k)) for i, k in enumerate(scope_a) if k in scope_b]
    extra = [i for i, k in enumerate(scope_b) if k not in scope_a]
    scope = scope_a + tuple(scope_b[i] for i in extra)
    table = {}
    for a, pa in table_a.items():
        for b, pb in table_b.items():
            if all(a[i] == b[j] for i, j in common):
                table[a + tuple(b[i] for i in extra)] = pa * pb
    return scope, table


def sum_out(factor: Tuple[Tuple[str, ...], dict], variable: str) -> Tuple[Tuple[str, ...], dict]:
    """对隐藏变量求和消元。"""
    scope, table = factor
    idx = scope.index(variable)
    acc = defaultdict(float)
    for vals, prob in table.items():
        acc[vals[:idx] + vals[idx + 1 :]] += prob
    return scope[:idx] + scope[idx + 1 :], dict(acc)


def infer(
    network: dict,
    query: str,
    evidence: dict,
    order: Optional[List[str]] = None,
) -> Tuple[List[Tuple[str, float]], float, List[dict], float]:
    """变量消元计算 P(query | evidence)，返回排序后验、归一化因子、中间过程和耗时(ms)。"""
    t0 = time.perf_counter()
    if query not in network or query in evidence:
        raise ValueError("查询变量必须存在且未被观测")
    for k, v in evidence.items():
        if k not in network or v not in network[k]["domain"]:
            raise ValueError(f"非法证据：{k}={v}")

    hidden = [k for k in network if k != query and k not in evidence]
    order = hidden if order is None else list(order)
    if len(order) != len(hidden) or set(order) != set(hidden):
        raise ValueError("消元顺序必须恰好包含全部隐藏变量")

    factors = [
        restrict(node["parents"] + (k,), node["cpt"], evidence)
        for k, node in network.items()
    ]

    trace = []
    for var in order:
        bucket = [f for f in factors if var in f[0]]
        product = reduce(multiply, bucket)
        scope, table = sum_out(product, var)
        trace.append(
            {
                "variable": var,
                "input_scopes": [f[0] for f in bucket],
                "product_rows": len(product[1]),
                "result_scope": scope,
                "result": [{"values": list(vals), "weight": p} for vals, p in table.items()],
            }
        )
        factors = [f for f in factors if var not in f[0]]
        factors.append((scope, table))

    _, final = reduce(multiply, factors)
    normalizer = sum(final.values())
    if normalizer <= 0:
        raise ValueError("证据联合概率为零，后验无定义")
    posterior = [(val, final.get((val,), 0.0) / normalizer) for val in network[query]["domain"]]
    posterior.sort(key=lambda item: -item[1])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return posterior, normalizer, trace, elapsed_ms
