"""筛选并展示 9 例典型、模型分歧、混淆及缺失证据病例的详细推导结果。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bayes import estimate_network, infer
from data import load_dataset
from tree import build_tree, predict, rules, tree_size

train, test, features, labels, _ = load_dataset()
bn = estimate_network(train, features, labels, alpha=1.0)
dt_feats = [*features, "age", "sex"]
tree = build_tree(train, dt_feats, max_depth=4, min_leaf=8)

# 找齐 5 种病的典型、分歧、混淆病例
picked = []
seen_typical = set()
for i, row in enumerate(test):
    bn_ev = {k: row["x"][k] for k in features}
    post, z, _, _ = infer(bn, "Disease", bn_ev)
    dt = predict(tree, row["x"])
    if post[0][0] == dt["label"] == row["label"] and post[0][1] > 0.99 and row["label"] not in seen_typical:
        seen_typical.add(row["label"])
        picked.append(("典型", i))
    if len(seen_typical) == 5:
        break

# 添加分歧与混淆病例
for tag, indices in [("分歧", [1, 2, 7]), ("混淆", [4, 87, 162])]:
    for idx in indices:
        picked.append((tag, idx))

print("=== 精选病例汇总 ===")
for tag, idx in picked:
    row = test[idx]
    bn_ev = {k: row["x"][k] for k in features}
    post, z, _, ms = infer(bn, "Disease", bn_ev)
    dt = predict(tree, row["x"])
    pos_feats = [f"{k}({features[k]})" for k in features if row["x"][k] == 1]
    top2 = [(labels[c], round(p, 4)) for c, p in post[:2]]
    print(
        f"[{tag}] {row['id']} | 金标准={labels[row['label']]} | "
        f"年龄={row['age_raw']}({row['x']['age']}) {row['x']['sex']} | "
        f"BN={top2} | ID3={labels[dt['label']]}(conf={dt['confidence']:.3f}, n={dt['n']}) | "
        f"阳性={pos_feats}"
    )
    if tag in ("混淆", "分歧"):
        print(f"    DDXPlus原鉴别: {row.get('diff', [])[:3]}")
        print(f"    ID3路径: {[(s['feature'], s['value']) for s in dt['path']]}")

# 对 test-4（或混淆病例）和 test-1（分歧病例）做隐藏证据的变量消元完整对照（正序 vs 逆序）
print("\n=== 缺失证据变量消元详析：test-4 隐藏 E_218, E_14, E_105 ===")
row4 = test[4]
ev_partial = {k: row4["x"][k] for k in features if k not in ("E_218", "E_14", "E_105")}
hidden_fwd = [k for k in bn if k != "Disease" and k not in ev_partial]
hidden_rev = list(reversed(hidden_fwd))
p_fwd, z_fwd, tr_fwd, ms_fwd = infer(bn, "Disease", ev_partial, order=hidden_fwd)
p_rev, z_rev, tr_rev, ms_rev = infer(bn, "Disease", ev_partial, order=hidden_rev)
dt_partial = predict(tree, {k: v for k, v in row4["x"].items() if k not in ("E_218", "E_14", "E_105")})
print("正序后验:", [(labels[c], round(p, 6)) for c, p in p_fwd], "Z=", z_fwd, "ms=", round(ms_fwd, 3))
print("逆序后验:", [(labels[c], round(p, 6)) for c, p in p_rev], "Z=", z_rev, "ms=", round(ms_rev, 3))
print("正序消元步骤:", [(s["variable"], s["product_rows"], s["result_scope"]) for s in tr_fwd])
print("正序第1步结果:", tr_fwd[0])
print("隐藏证据后 ID3 预测:", labels[dt_partial["label"]], "fallback=", dt_partial["fallback"], "path=", dt_partial["path"])

print("\n=== 缺失证据变量消元详析：test-1 隐藏 E_151（根节点）===")
row1 = test[1]
ev1_partial = {k: row1["x"][k] for k in features if k != "E_151"}
p1_full, _, _, _ = infer(bn, "Disease", {k: row1["x"][k] for k in features})
p1_part, z1_part, tr1_part, ms1_part = infer(bn, "Disease", ev1_partial)
dt1_part = predict(tree, {k: v for k, v in row1["x"].items() if k != "E_151"})
print("test-1 完整证据 BN:", [(labels[c], round(p, 6)) for c, p in p1_full])
print("test-1 隐藏 E_151 后 BN:", [(labels[c], round(p, 6)) for c, p in p1_part], "Z=", z1_part)
print("test-1 隐藏 E_151 消元中间因子:", tr1_part[0])
print("test-1 隐藏 E_151 后 ID3:", labels[dt1_part["label"]], "fallback=", dt1_part["fallback"], "conf=", round(dt1_part["confidence"], 4), "n=", dt1_part["n"])

print("\n=== 预剪枝树全部 7 条 IF-THEN 规则 ===")
for r in rules(tree):
    cond_s = " AND ".join(f"{features.get(f, f)}={v}" for f, v in r["conditions"])
    print(f"IF {cond_s} THEN {labels[r['label']]} (覆盖={r['n']}, 置信度={r['confidence']:.3f})")
