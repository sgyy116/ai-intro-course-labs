"""运行线性核/RBF 核 SVM、超参数敏感性与 KNN 对照实验。"""

from __future__ import annotations

from datasets import DATASETS
from svm_core import evaluate_classifier, fit_svm, knn_predict, svm_predict, svm_score_detail


def main() -> None:
    print("=== 1. 三组数据集上的线性核 SVM vs RBF 核 SVM vs KNN (K=3) ===")
    for key in ("digits_01", "rings", "metal_parts"):
        ds = DATASETS[key]()
        tx, ty = ds["train_x"], ds["train_y"]
        vx, vy = ds["test_x"], ds["test_y"]

        m_lin = fit_svm(tx, ty, kind="linear", c=2.0, gamma=3.0)
        e_lin = evaluate_classifier(vx, vy, lambda q, m=m_lin: svm_predict(m, q))

        m_rbf = fit_svm(tx, ty, kind="rbf", c=2.0, gamma=3.0)
        e_rbf = evaluate_classifier(vx, vy, lambda q, m=m_rbf: svm_predict(m, q))

        e_knn = evaluate_classifier(vx, vy, lambda q: knn_predict(tx, ty, q, k=3))

        print(f"\n[{ds['name']}] train={len(tx)}, test={len(vx)}")
        print(f"  SVM(线性核, C=2.0):  acc={e_lin['accuracy']} ({e_lin['correct']}/{e_lin['total']}) F1={e_lin['f1']} SV={len(m_lin['support'])} sweeps={m_lin['sweeps']} b={m_lin['b']:.3f}")
        print(f"  SVM(RBF核, C=2, γ=3): acc={e_rbf['accuracy']} ({e_rbf['correct']}/{e_rbf['total']}) F1={e_rbf['f1']} SV={len(m_rbf['support'])} sweeps={m_rbf['sweeps']} b={m_rbf['b']:.3f}")
        print(f"  KNN(K=3) 基线:       acc={e_knn['accuracy']} ({e_knn['correct']}/{e_knn['total']}) F1={e_knn['f1']}")

    print("\n=== 2. 金属零件缺陷检测 (metal_parts) 超参数 C × γ 网格敏感性 ===")
    ds = DATASETS["metal_parts"]()
    tx, ty = ds["train_x"], ds["train_y"]
    vx, vy = ds["test_x"], ds["test_y"]
    for c in (0.2, 0.5, 2.0, 6.0):
        for gamma in (0.5, 1.5, 3.0, 8.0):
            m = fit_svm(tx, ty, kind="rbf", c=c, gamma=gamma)
            tr_e = evaluate_classifier(tx, ty, lambda q, mod=m: svm_predict(mod, q))
            te_e = evaluate_classifier(vx, vy, lambda q, mod=m: svm_predict(mod, q))
            print(
                f"  C={c:<3} gamma={gamma:<3} | train_acc={tr_e['accuracy']:<6} test_acc={te_e['accuracy']:<6} "
                f"F1={te_e['f1']:<6} SV={len(m['support']):>3}/{len(tx)} sweeps={m['sweeps']:>3} ms={m['train_ms']}"
            )

    print("\n=== 3. 默认 RBF 模型 (C=2.0, γ=3.0) 在 metal_parts 留出样本上的判别与前三支持向量贡献 ===")
    best_m = fit_svm(tx, ty, kind="rbf", c=2.0, gamma=3.0)
    for idx in (0, 1, 2, 5):
        q = vx[idx]
        score, contribs = svm_score_detail(best_m, q)
        pred = 1 if score >= 0 else -1
        top3 = [
            f"SV#{c['index']}({c['point']}, y={c['label']:+d}, α={c['alpha']:.3f}, contrib={c['contrib']:+.3f})"
            for c in contribs[:3]
        ]
        print(f"  test[{idx}] pt={q} 金标准={vy[idx]:+d} 判别分={score:+.3f} 预测={pred:+d} | {'; '.join(top3)}")


if __name__ == "__main__":
    main()
