"""从零实现 ID3 决策树（信息增益、预剪枝、未知值回退与 IF-THEN 规则提取）。"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import log2
from typing import Dict, Iterable, List, Optional, Tuple


def entropy(rows: List[dict]) -> float:
    counts = Counter(row["label"] for row in rows)
    n = len(rows)
    return -sum((c / n) * log2(c / n) for c in counts.values())


def score_split(rows: List[dict], feature: str) -> Tuple[float, Dict[object, List[dict]]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["x"][feature]].append(row)
    n = len(rows)
    weighted = sum((len(g) / n) * entropy(g) for g in groups.values())
    return entropy(rows) - weighted, dict(groups)


def build_tree(
    rows: List[dict],
    features: Iterable[str],
    max_depth: Optional[int] = 4,
    min_leaf: int = 8,
) -> dict:
    if not rows or min_leaf < 1 or (max_depth is not None and max_depth < 0):
        raise ValueError("请检查训练集、最大深度与最小叶样本数")

    def grow(subset: List[dict], available: List[str], depth: int) -> dict:
        counts = Counter(row["label"] for row in subset)
        majority = min(counts, key=lambda k: (-counts[k], k))
        node = {
            "label": majority,
            "counts": dict(counts),
            "n": len(subset),
        }
        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node

        best_gain = 1e-9
        best = None
        for feat in available:
            gain, groups = score_split(subset, feat)
            if len(groups) > 1 and min(map(len, groups.values())) >= min_leaf and gain > best_gain:
                best_gain = gain
                best = (feat, groups)

        if best is None:
            return node

        feat, groups = best
        remaining = [f for f in available if f != feat]
        node["feature"] = feat
        node["gain"] = best_gain
        node["children"] = {
            val: grow(group, remaining, depth + 1)
            for val, group in groups.items()
        }
        return node

    return grow(rows, list(features), 0)


def predict(node: dict, evidence: dict) -> dict:
    path = []
    while "children" in node:
        feat = node["feature"]
        val = evidence.get(feat)
        child = node["children"].get(val)
        path.append({"feature": feat, "value": val, "fallback": child is None})
        if child is None:
            break
        node = child
    return {
        "label": node["label"],
        "path": path,
        "counts": node["counts"],
        "n": node["n"],
        "confidence": node["counts"][node["label"]] / node["n"],
        "fallback": bool(path and path[-1]["fallback"]),
    }


def rules(node: dict, conditions: Tuple[Tuple[str, object], ...] = ()) -> List[dict]:
    if "children" not in node:
        return [
            {
                "conditions": conditions,
                "label": node["label"],
                "n": node["n"],
                "confidence": node["counts"][node["label"]] / node["n"],
            }
        ]
    out = []
    for val, child in node["children"].items():
        out.extend(rules(child, conditions + ((node["feature"], val),)))
    return out


def tree_size(node: dict) -> dict:
    if "children" not in node:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    children = [tree_size(c) for c in node["children"].values()]
    return {
        "nodes": 1 + sum(c["nodes"] for c in children),
        "leaves": sum(c["leaves"] for c in children),
        "depth": 1 + max(c["depth"] for c in children),
    }
