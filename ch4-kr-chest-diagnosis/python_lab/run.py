"""训练胸痛鉴别诊断贝叶斯网络与 ID3 决策树，支持病例推导、缺失证据实验与全测试集评估。"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from bayes import estimate_network, infer
from data import load_dataset
from tree import build_tree, predict, rules, tree_size


def evaluate(rows: list[dict], labels: dict[str, str], classifier) -> dict:
    t0 = time.perf_counter()
    label_keys = list(labels)
    pairs = Counter((row["label"], classifier(row["x"])) for row in rows)
    matrix = [[pairs[a, p] for p in label_keys] for a in label_keys]
    correct = sum(matrix[i][i] for i in range(len(label_keys)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "accuracy": round(correct / len(rows), 4),
        "correct": correct,
        "total": len(rows),
        "elapsed_ms": round(elapsed_ms, 2),
        "matrix": matrix,
    }


def scan_representative_cases(test_rows, bn, tree, features, labels):
    """在 1000 条测试集中筛选典型、非典型、模型分歧及多鉴别混淆病例。"""
    found = {"typical": [], "disagree": [], "confusing": []}
    for idx, row in enumerate(test_rows):
        bn_ev = {k: row["x"][k] for k in features}
        post, _, _, _ = infer(bn, "Disease", bn_ev)
        bn_top, bn_p1 = post[0]
        bn_second, bn_p2 = post[1]
        dt_res = predict(tree, row["x"])
        dt_top = dt_res["label"]
        gold = row["label"]

        if bn_top == dt_top == gold and bn_p1 > 0.98 and len(found["typical"]) < 5:
            if all(test_rows[i]["label"] != gold for i in found["typical"]):
                found["typical"].append(idx)
        if bn_top != dt_top and (bn_top == gold or dt_top == gold) and len(found["disagree"]) < 5:
            found["disagree"].append(idx)
        if bn_p1 < 0.85 and len(row.get("diff", [])) >= 2 and len(found["confusing"]) < 5:
            found["confusing"].append(idx)

    return found


def run_single_case(
    case_idx: int,
    test_rows: list[dict],
    bn: dict,
    tree: dict,
    features: dict[str, str],
    labels: dict[str, str],
    hide_keys: list[str],
    order_mode: str,
) -> dict:
    row = test_rows[case_idx]
    bn_ev = {k: row["x"][k] for k in features if k not in hide_keys}
    dt_ev = {k: v for k, v in row["x"].items() if k not in hide_keys}

    hidden_vars = [k for k in bn if k != "Disease" and k not in bn_ev]
    if order_mode == "reverse":
        hidden_vars = list(reversed(hidden_vars))

    posterior, z, trace, bn_ms = infer(bn, "Disease", bn_ev, order=hidden_vars)
    dt_res = predict(tree, dt_ev)

    return {
        "case_id": row["id"],
        "case_index": case_idx,
        "gold_code": row["label"],
        "gold_name": labels[row["label"]],
        "age": row["age_raw"],
        "age_group": row["x"]["age"],
        "sex": row["x"]["sex"],
        "hidden_evidences": hide_keys,
        "positive_evidences": [f"{k}({features[k]})" for k in features if k not in hide_keys and row["x"][k] == 1],
        "ddxplus_diff": row.get("diff", []),
        "bayes": {
            "order_mode": order_mode,
            "normalizer_p_evidence": z,
            "elapsed_ms": round(bn_ms, 3),
            "posterior": [(code, labels[code], round(p, 6)) for code, p in posterior],
            "trace_steps": len(trace),
            "trace_preview": trace[:3],
        },
        "tree": {
            "pred_code": dt_res["label"],
            "pred_name": labels[dt_res["label"]],
            "confidence": round(dt_res["confidence"], 4),
            "n": dt_res["n"],
            "fallback": dt_res["fallback"],
            "path": [
                {
                    "feature": step["feature"],
                    "name": features.get(step["feature"], step["feature"]),
                    "value": step["value"],
                    "fallback": step["fallback"],
                }
                for step in dt_res["path"]
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DDXPlus 胸痛鉴别诊断系统（贝叶斯网络 + ID3 决策树）")
    parser.add_argument("--case", type=int, default=0, help="测试集病例索引 (0-999)")
    parser.add_argument("--hide", nargs="*", default=[], help="隐藏的证据编号，如 E_218 E_14")
    parser.add_argument("--order", choices=["forward", "reverse"], default="forward", help="变量消元顺序")
    parser.add_argument("--alpha", type=float, default=1.0, help="拉普拉斯平滑系数")
    parser.add_argument("--depth", type=int, default=4, help="ID3 预剪枝最大深度")
    parser.add_argument("--min-leaf", type=int, default=8, help="ID3 最小叶样本数")
    parser.add_argument("--evaluate", action="store_true", help="运行 1000 例留出集评估")
    parser.add_argument("--scan", action="store_true", help="扫描典型/分歧/混淆病例")
    args = parser.parse_args()

    train, test, features, labels, _ = load_dataset()
    all_dt_features = [*features, "age", "sex"]

    t_bn = time.perf_counter()
    bn = estimate_network(train, features, labels, alpha=args.alpha)
    bn_train_ms = (time.perf_counter() - t_bn) * 1000.0

    t_dt = time.perf_counter()
    tree = build_tree(train, all_dt_features, max_depth=args.depth, min_leaf=args.min_leaf)
    dt_train_ms = (time.perf_counter() - t_dt) * 1000.0

    baseline = build_tree(train, all_dt_features, max_depth=None, min_leaf=1)

    output = {
        "model_info": {
            "bn_nodes": len(bn),
            "bn_train_ms": round(bn_train_ms, 2),
            "dt_train_ms": round(dt_train_ms, 2),
            "dt_pruned_size": tree_size(tree),
            "dt_unpruned_size": tree_size(baseline),
            "dt_root_feature": f"{tree['feature']}({features.get(tree['feature'], tree['feature'])})",
            "dt_root_gain": round(tree["gain"], 4),
            "dt_rules_count": len(rules(tree)),
        },
        "case_result": run_single_case(args.case, test, bn, tree, features, labels, args.hide, args.order),
    }

    if args.scan:
        output["scanned_cases"] = scan_representative_cases(test, bn, tree, features, labels)

    if args.evaluate:
        output["evaluation"] = {
            "labels": list(labels.values()),
            "bayes_net": evaluate(test, labels, lambda x: infer(bn, "Disease", {k: x[k] for k in features})[0][0][0]),
            "id3_pruned": evaluate(test, labels, lambda x: predict(tree, x)["label"]),
            "id3_unpruned": evaluate(test, labels, lambda x: predict(baseline, x)["label"]),
        }

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
