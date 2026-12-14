"""支持向量机（简化 SMO）决策边界与金属零件表面缺陷检测可视化工作台。"""

from __future__ import annotations

import ctypes
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from datasets import DATASETS
from svm_core import evaluate_classifier, fit_svm, knn_predict, svm_predict, svm_score_detail


class SVMWorkbenchApp:
    COLORS = {
        "bg": "#f8fafc",
        "panel": "#ffffff",
        "border": "#cbd5e1",
        "neg_bg": "#dbeafe",
        "pos_bg": "#fee2e2",
        "neg_pt": "#1d4ed8",
        "pos_pt": "#dc2626",
        "sv_ring": "#0f172a",
        "query": "#16a34a",
        "text": "#0f172a",
        "muted": "#64748b",
    }

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("支持向量机（简化 SMO）与金属零件缺陷筛查工作台")
        self.root.geometry("1380x840+20+20")
        self.root.configure(bg=self.COLORS["bg"])

        self.ds_var = tk.StringVar(value="metal_parts")
        self.kernel_var = tk.StringVar(value="rbf")
        self.c_var = tk.DoubleVar(value=2.0)
        self.gamma_var = tk.DoubleVar(value=3.0)
        self.show_test_var = tk.BooleanVar(value=True)

        self.ds = None
        self.model = None
        self.query_pt = (0.2488, 0.3985)

        self._build_ui()
        self.load_dataset("metal_parts")

    def _build_ui(self) -> None:
        left = tk.Frame(self.root, width=280, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 4), pady=8)
        left.pack_propagate(False)

        mid = tk.Frame(self.root, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        mid.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=8)

        right = tk.Frame(self.root, width=380, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 8), pady=8)
        right.pack_propagate(False)

        # 左栏：数据集与模型参数
        tk.Label(left, text="数据场景", font=("Microsoft YaHei", 10, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=12, pady=(10, 4))
        for k, txt in [
            ("metal_parts", "金属零件表面缺陷检测"),
            ("rings", "非线性同心环对照"),
            ("digits_01", "数字字形 0/1 墨迹特征"),
        ]:
            tk.Radiobutton(left, text=txt, variable=self.ds_var, value=k, command=lambda key=k: self.load_dataset(key), bg=self.COLORS["panel"], anchor="w").pack(fill=tk.X, padx=12)

        tk.Label(left, text="核函数与超参数", font=("Microsoft YaHei", 10, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=12, pady=(12, 4))
        for k, txt in [("rbf", "RBF 高斯核"), ("linear", "线性核")]:
            tk.Radiobutton(left, text=txt, variable=self.kernel_var, value=k, command=self.retrain, bg=self.COLORS["panel"], anchor="w").pack(fill=tk.X, padx=12)

        tk.Label(left, text="惩罚系数 C", bg=self.COLORS["panel"]).pack(anchor="w", padx=12, pady=(8, 0))
        tk.Scale(left, from_=0.2, to=6.0, resolution=0.2, orient=tk.HORIZONTAL, variable=self.c_var, command=lambda _: self.retrain(), bg=self.COLORS["panel"], highlightthickness=0).pack(fill=tk.X, padx=12)

        tk.Label(left, text="RBF 带宽 γ", bg=self.COLORS["panel"]).pack(anchor="w", padx=12, pady=(6, 0))
        tk.Scale(left, from_=0.5, to=8.0, resolution=0.5, orient=tk.HORIZONTAL, variable=self.gamma_var, command=lambda _: self.retrain(), bg=self.COLORS["panel"], highlightthickness=0).pack(fill=tk.X, padx=12)

        tk.Checkbutton(left, text="叠加显示留出测试样本（菱形）", variable=self.show_test_var, command=self.draw_plot, bg=self.COLORS["panel"]).pack(anchor="w", padx=12, pady=(8, 4))

        tk.Label(left, text="图例说明", font=("Microsoft YaHei", 10, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=12, pady=(10, 4))
        self.legend_lbl = tk.Label(
            left,
            text="蓝圆点：负类（合格/内环/数字0）\n红圆点：正类（缺陷/外环/数字1）\n黑外圈：支持向量（α > 0）\n绿十字：当前点击查询样本\n浅蓝/浅红底色：决策区域 f(x)<0 / >0\n\n提示：在右侧画布任意点击即可\n实时计算该点判别分与支持向量贡献。",
            justify=tk.LEFT,
            anchor="w",
            wraplength=250,
            font=("Microsoft YaHei", 9),
            bg="#f1f5f9",
            padx=8,
            pady=8,
        )
        self.legend_lbl.pack(fill=tk.X, padx=12, pady=4)

        # 中央画布
        self.plot_title = tk.Label(mid, text="", font=("Microsoft YaHei", 10, "bold"), bg=self.COLORS["panel"])
        self.plot_title.pack(anchor="w", padx=12, pady=(10, 4))
        self.canvas = tk.Canvas(mid, width=640, height=640, bg="#ffffff", highlightthickness=1, highlightbackground=self.COLORS["border"])
        self.canvas.pack(expand=True, padx=12, pady=(0, 12))
        self.canvas.bind("<Button-1>", self.on_plot_click)

        # 右栏：指标、对照与支持向量贡献
        tk.Label(right, text="模型评估指标", font=("Microsoft YaHei", 10, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=12, pady=(10, 4))
        self.metrics_lbl = tk.Label(right, text="", justify=tk.LEFT, anchor="w", wraplength=330, font=("Microsoft YaHei", 9), bg="#f1f5f9", padx=8, pady=8)
        self.metrics_lbl.pack(fill=tk.X, padx=12)

        tk.Label(right, text="当前查询点判别与前三支持向量贡献", font=("Microsoft YaHei", 10, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=12, pady=(12, 4))
        self.query_box = tk.Text(right, height=13, font=("Consolas", 9), bg="#f1f5f9", relief=tk.FLAT, wrap=tk.WORD)
        self.query_box.pack(fill=tk.X, padx=12)

        tk.Label(right, text="同场景核函数与 KNN 基线对比", font=("Microsoft YaHei", 10, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=12, pady=(12, 4))
        self.cmp_box = tk.Text(right, height=10, font=("Consolas", 9), bg="#f1f5f9", relief=tk.FLAT, wrap=tk.NONE)
        self.cmp_box.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 10))

    def load_dataset(self, key: str) -> None:
        self.ds_var.set(key)
        self.ds = DATASETS[key]()
        self.query_pt = self.ds["test_x"][0]
        self.retrain()

    def retrain(self) -> None:
        if not self.ds:
            return
        tx, ty = self.ds["train_x"], self.ds["train_y"]
        vx, vy = self.ds["test_x"], self.ds["test_y"]
        kind = self.kernel_var.get()
        c = self.c_var.get()
        gamma = self.gamma_var.get()

        self.model = fit_svm(tx, ty, kind=kind, c=c, gamma=gamma)
        tr_e = evaluate_classifier(tx, ty, lambda q: svm_predict(self.model, q))
        te_e = evaluate_classifier(vx, vy, lambda q: svm_predict(self.model, q))
        m_lin = fit_svm(tx, ty, kind="linear", c=c, gamma=gamma)
        e_lin = evaluate_classifier(vx, vy, lambda q: svm_predict(m_lin, q))
        e_knn = evaluate_classifier(vx, vy, lambda q: knn_predict(tx, ty, q, k=3))

        self.plot_title.config(text=f"{self.ds['name']} | {self.ds['x_label']} vs {self.ds['y_label']}")
        self.metrics_lbl.config(
            text=(
                f"核函数：{kind.upper()} | C={c:.1f}, γ={gamma:.1f}\n"
                f"训练集准确率：{tr_e['accuracy']*100:.1f}% ({tr_e['correct']}/{tr_e['total']})\n"
                f"留出集准确率：{te_e['accuracy']*100:.1f}% ({te_e['correct']}/{te_e['total']}) | F1={te_e['f1']:.3f}\n"
                f"支持向量：{len(self.model['support'])} / {len(tx)} 个 | 偏置 b={self.model['b']:.3f}\n"
                f"SMO 扫描轮数：{self.model['sweeps']} 轮（{'已收敛' if self.model['converged'] else '达上限'}） | 耗时：{self.model['train_ms']} ms"
            )
        )

        self.cmp_box.delete("1.0", tk.END)
        lines = [
            f"模型            留出准确率   F1    支持向量",
            "-" * 42,
            f"SVM(线性核)     {e_lin['accuracy']*100:>6.1f}%   {e_lin['f1']:.3f}   {len(m_lin['support']):>4}",
            f"SVM(当前核)     {te_e['accuracy']*100:>6.1f}%   {te_e['f1']:.3f}   {len(self.model['support']):>4}",
            f"KNN(K=3)基线    {e_knn['accuracy']*100:>6.1f}%   {e_knn['f1']:.3f}      —",
        ]
        self.cmp_box.insert("1.0", "\n".join(lines))
        self.draw_plot()
        self.update_query_info()

    def on_plot_click(self, event: tk.Event) -> None:
        pad = 36
        span = 640 - 2 * pad
        x1 = max(0.0, min(1.0, (event.x - pad) / span))
        x2 = max(0.0, min(1.0, 1.0 - (event.y - pad) / span))
        self.query_pt = (round(x1, 4), round(x2, 4))
        self.draw_plot()
        self.update_query_info()

    def update_query_info(self) -> None:
        if not self.model:
            return
        score, contribs = svm_score_detail(self.model, self.query_pt)
        pred_lbl = self.ds["pos_name"] if score >= 0 else self.ds["neg_name"]
        lines = [
            f"查询坐标：x1={self.query_pt[0]:.4f}, x2={self.query_pt[1]:.4f}",
            f"判别分数 f(x) = {score:+.4f}",
            f"预测类别：{pred_lbl}\n",
            "贡献度前 3 项支持向量：",
        ]
        for c in contribs[:3]:
            cls_s = "+1" if c["label"] == 1 else "-1"
            lines.append(
                f"#{c['index']:>3} ({c['point'][0]:.3f},{c['point'][1]:.3f}) y={cls_s} "
                f"α={c['alpha']:.2f} K={c['k']:.3f} 贡献={c['contrib']:+.3f}"
            )
        self.query_box.delete("1.0", tk.END)
        self.query_box.insert("1.0", "\n".join(lines))

    def draw_plot(self) -> None:
        if not self.model:
            return
        self.canvas.delete("all")
        w = 640
        pad = 36
        span = w - 2 * pad
        grid_n = 36
        cell = span / grid_n

        # 绘制决策区域网格底色
        for gx in range(grid_n):
            for gy in range(grid_n):
                x1 = (gx + 0.5) / grid_n
                x2 = 1.0 - (gy + 0.5) / grid_n
                sc, _ = svm_score_detail(self.model, (x1, x2))
                if abs(sc) < 0.18:
                    fill = "#fef9c3"  # 接近边界带
                elif sc >= 0:
                    fill = "#fee2e2"
                else:
                    fill = "#dbeafe"
                px = pad + gx * cell
                py = pad + gy * cell
                self.canvas.create_rectangle(px, py, px + cell + 0.5, py + cell + 0.5, fill=fill, outline="")

        def to_px(pt):
            return pad + pt[0] * span, pad + (1.0 - pt[1]) * span

        sv_indices = {sv["index"] for sv in self.model["support"]}
        for idx, (pt, lbl) in enumerate(zip(self.ds["train_x"], self.ds["train_y"])):
            px, py = to_px(pt)
            fill = self.COLORS["pos_pt"] if lbl == 1 else self.COLORS["neg_pt"]
            if idx in sv_indices:
                self.canvas.create_oval(px - 7, py - 7, px + 7, py + 7, outline=self.COLORS["sv_ring"], width=2)
            self.canvas.create_oval(px - 4.5, py - 4.5, px + 4.5, py + 4.5, fill=fill, outline="#ffffff", width=1)

        if self.show_test_var.get():
            for pt, lbl in zip(self.ds["test_x"], self.ds["test_y"]):
                px, py = to_px(pt)
                fill = self.COLORS["pos_pt"] if lbl == 1 else self.COLORS["neg_pt"]
                self.canvas.create_polygon(px, py - 5, px + 5, py, px, py + 5, px - 5, py, fill=fill, outline="#0f172a", width=1)

        qx, qy = to_px(self.query_pt)
        self.canvas.create_line(qx - 8, qy, qx + 8, qy, fill=self.COLORS["query"], width=2.5)
        self.canvas.create_line(qx, qy - 8, qx, qy + 8, fill=self.COLORS["query"], width=2.5)
        self.canvas.create_rectangle(pad, pad, w - pad, w - pad, outline="#475569", width=1.2)


def main() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    SVMWorkbenchApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
