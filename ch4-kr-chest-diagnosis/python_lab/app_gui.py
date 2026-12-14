"""DDXPlus 胸痛鉴别诊断交互工作台（Tkinter 实现：贝叶斯网络变量消元 + ID3 决策树）。"""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bayes import estimate_network, infer
from data import load_dataset
from run import evaluate
from tree import build_tree, predict, rules, tree_size


class ChestDiagnosisApp:
    COLORS = {
        "bg": "#f8fafc",
        "panel": "#ffffff",
        "border": "#cbd5e1",
        "accent": "#0284c7",
        "good": "#16a34a",
        "warn": "#d97706",
        "bad": "#dc2626",
        "text": "#0f172a",
        "muted": "#64748b",
    }

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("DDXPlus 胸痛鉴别诊断工作台（贝叶斯网络与 ID3 决策树）")
        self.root.geometry("1440x880+20+20")
        self.root.configure(bg=self.COLORS["bg"])

        self.train, self.test, self.features, self.labels, self.feat_types = load_dataset()
        self.all_dt_feats = [*self.features, "age", "sex"]

        self.alpha_var = tk.DoubleVar(value=1.0)
        self.order_var = tk.StringVar(value="forward")
        self.depth_var = tk.IntVar(value=4)
        self.leaf_var = tk.IntVar(value=8)
        self.case_var = tk.StringVar(value="test-0")
        self.ev_vars: dict[str, tk.StringVar] = {}

        self.bn = None
        self.tree = None
        self.baseline = None

        self._build_ui()
        self.rebuild_models()
        self.load_case_by_id("test-0")

    def _build_ui(self) -> None:
        nb = ttk.Notebook(self.root)
        nb.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        tab_diag = tk.Frame(nb, bg=self.COLORS["bg"])
        tab_eval = tk.Frame(nb, bg=self.COLORS["bg"])
        nb.add(tab_diag, text="病例推理与知识推导")
        nb.add(tab_eval, text="1000 例留出集评估与规则表")
        self.notebook = nb
        self.tab_eval = tab_eval

        self._build_diag_tab(tab_diag)
        self._build_eval_tab(tab_eval)

    def _build_diag_tab(self, parent: tk.Frame) -> None:
        left = tk.Frame(parent, width=320, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8), pady=4)
        left.pack_propagate(False)

        mid = tk.Frame(parent, bg=self.COLORS["bg"])
        mid.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=4)

        right = tk.Frame(parent, width=440, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0), pady=4)
        right.pack_propagate(False)

        # 左栏：预设典型/分歧/混淆病例与证据切换
        tk.Label(left, text="精选测试病例（点击加载）", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=10, pady=(8, 4))
        preset_frame = tk.Frame(left, bg=self.COLORS["panel"])
        preset_frame.pack(fill=tk.X, padx=10)
        presets = [
            ("test-0", "test-0 心梗"),
            ("test-3", "test-3 肺栓塞"),
            ("test-5", "test-5 心包炎"),
            ("test-8", "test-8 反流"),
            ("test-10", "test-10 心绞痛"),
            ("test-1", "test-1 分歧"),
            ("test-7", "test-7 分歧"),
            ("test-4", "test-4 混淆"),
            ("test-162", "test-162 误判"),
        ]
        for idx, (cid, label) in enumerate(presets):
            tk.Button(
                preset_frame, text=label, relief=tk.GROOVE, pady=1,
                command=lambda c=cid: self.load_case_by_id(c),
            ).grid(row=idx // 3, column=idx % 3, padx=2, pady=2, sticky="ew")
        for col in range(3):
            preset_frame.columnconfigure(col, weight=1)

        self.case_meta_lbl = tk.Label(left, text="", justify=tk.LEFT, anchor="w", wraplength=285, font=("Microsoft YaHei", 9), bg="#f1f5f9", fg=self.COLORS["text"], padx=8, pady=6)
        self.case_meta_lbl.pack(fill=tk.X, padx=10, pady=(6, 4))

        tk.Label(left, text="观测证据（1=是，0=否，?=未知）", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=10, pady=(4, 2))
        ev_container = tk.Frame(left, bg=self.COLORS["panel"])
        ev_container.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        for idx, (code, name) in enumerate(self.features.items()):
            var = tk.StringVar(value="0")
            self.ev_vars[code] = var
            row_f = tk.Frame(ev_container, bg=self.COLORS["panel"])
            row_f.pack(fill=tk.X, pady=1)
            tk.Label(row_f, text=f"{code} {name}", font=("Microsoft YaHei", 8), bg=self.COLORS["panel"], width=18, anchor="w").pack(side=tk.LEFT)
            for opt in ("1", "0", "?"):
                tk.Radiobutton(
                    row_f, text=opt, variable=var, value=opt,
                    command=self.run_inference, bg=self.COLORS["panel"], font=("Consolas", 8), padx=2, pady=0,
                ).pack(side=tk.LEFT)

        # 中栏：贝叶斯后验概率条 + 模型参数控制 + 变量消元过程
        bn_card = tk.Frame(mid, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        bn_card.pack(fill=tk.X, padx=4, pady=(0, 8))
        tk.Label(bn_card, text="01 贝叶斯网络精确推理（变量消元）", font=("Microsoft YaHei", 10, "bold"), bg=self.COLORS["panel"], fg=self.COLORS["accent"]).pack(anchor="w", padx=12, pady=(8, 4))

        ctrl_f = tk.Frame(bn_card, bg=self.COLORS["panel"])
        ctrl_f.pack(fill=tk.X, padx=12, pady=(0, 4))
        tk.Label(ctrl_f, text="平滑 α:", bg=self.COLORS["panel"]).pack(side=tk.LEFT)
        tk.Spinbox(ctrl_f, from_=0.5, to=5.0, increment=0.5, textvariable=self.alpha_var, width=5, command=self.rebuild_models).pack(side=tk.LEFT, padx=(2, 12))
        tk.Label(ctrl_f, text="消元顺序:", bg=self.COLORS["panel"]).pack(side=tk.LEFT)
        tk.Radiobutton(ctrl_f, text="正序", variable=self.order_var, value="forward", command=self.run_inference, bg=self.COLORS["panel"]).pack(side=tk.LEFT)
        tk.Radiobutton(ctrl_f, text="逆序", variable=self.order_var, value="reverse", command=self.run_inference, bg=self.COLORS["panel"]).pack(side=tk.LEFT)
        self.bn_meta_lbl = tk.Label(ctrl_f, text="", bg=self.COLORS["panel"], fg=self.COLORS["muted"])
        self.bn_meta_lbl.pack(side=tk.RIGHT)

        self.bn_canvas = tk.Canvas(bn_card, height=190, bg="#ffffff", highlightthickness=0)
        self.bn_canvas.pack(fill=tk.X, padx=12, pady=(2, 8))

        trace_card = tk.Frame(mid, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        trace_card.pack(fill=tk.BOTH, expand=True, padx=4)
        tk.Label(trace_card, text="变量消元中间因子与计算记录", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=12, pady=(8, 4))
        self.trace_box = tk.Text(trace_card, font=("Consolas", 9), bg="#f1f5f9", relief=tk.FLAT)
        self.trace_box.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 10))

        # 右栏：ID3 决策树预测路径、参数与 DDXPlus 原始鉴别对照
        dt_card = tk.Frame(right, bg=self.COLORS["panel"])
        dt_card.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
        tk.Label(dt_card, text="02 ID3 决策树分类路径", font=("Microsoft YaHei", 10, "bold"), bg=self.COLORS["panel"], fg=self.COLORS["good"]).pack(anchor="w", pady=(0, 4))

        dt_ctrl = tk.Frame(dt_card, bg=self.COLORS["panel"])
        dt_ctrl.pack(fill=tk.X, pady=(0, 6))
        tk.Label(dt_ctrl, text="最大深度:", bg=self.COLORS["panel"]).pack(side=tk.LEFT)
        tk.Spinbox(dt_ctrl, from_=1, to=10, textvariable=self.depth_var, width=4, command=self.rebuild_models).pack(side=tk.LEFT, padx=(2, 10))
        tk.Label(dt_ctrl, text="最小叶样本:", bg=self.COLORS["panel"]).pack(side=tk.LEFT)
        tk.Spinbox(dt_ctrl, from_=1, to=40, textvariable=self.leaf_var, width=4, command=self.rebuild_models).pack(side=tk.LEFT, padx=2)

        self.dt_summary_lbl = tk.Label(dt_card, text="", justify=tk.LEFT, anchor="w", wraplength=400, font=("Microsoft YaHei", 9), bg="#f1f5f9", padx=8, pady=6)
        self.dt_summary_lbl.pack(fill=tk.X, pady=(0, 6))

        tk.Label(dt_card, text="根到叶判定路径与触发规则", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", pady=(4, 2))
        self.dt_path_box = tk.Text(dt_card, height=12, font=("Microsoft YaHei", 9), bg="#f1f5f9", relief=tk.FLAT, wrap=tk.WORD)
        self.dt_path_box.pack(fill=tk.X, pady=(0, 8))

        tk.Label(dt_card, text="DDXPlus 原始鉴别诊断概率参考", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", pady=(4, 2))
        self.diff_box = tk.Text(dt_card, height=8, font=("Consolas", 9), bg="#f1f5f9", relief=tk.FLAT)
        self.diff_box.pack(fill=tk.BOTH, expand=True)

    def _build_eval_tab(self, parent: tk.Frame) -> None:
        top = tk.Frame(parent, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        top.pack(fill=tk.X, padx=8, pady=6)
        tk.Button(top, text="运行 1,000 例留出集评估", command=self.run_evaluation, relief=tk.GROOVE).pack(side=tk.LEFT, padx=10, pady=8)
        self.eval_lbl = tk.Label(top, text="点击按钮计算贝叶斯网络、预剪枝 ID3 与未剪枝 ID3 准确率及混淆矩阵", bg=self.COLORS["panel"], font=("Microsoft YaHei", 9))
        self.eval_lbl.pack(side=tk.LEFT, padx=8)

        body = tk.Frame(parent, bg=self.COLORS["bg"])
        body.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        self.eval_box = tk.Text(body, font=("Consolas", 10), bg="#ffffff", relief=tk.SOLID, bd=1)
        self.eval_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        self.rules_box = tk.Text(body, width=62, font=("Microsoft YaHei", 9), bg="#ffffff", relief=tk.SOLID, bd=1)
        self.rules_box.pack(side=tk.RIGHT, fill=tk.Y)

    def rebuild_models(self) -> None:
        self.bn = estimate_network(self.train, self.features, self.labels, alpha=self.alpha_var.get())
        self.tree = build_tree(self.train, self.all_dt_feats, max_depth=self.depth_var.get(), min_leaf=self.leaf_var.get())
        self.baseline = build_tree(self.train, self.all_dt_feats, max_depth=None, min_leaf=1)
        if hasattr(self, "ev_vars") and self.ev_vars:
            self.run_inference()

    def load_case_by_id(self, case_id: str) -> None:
        idx = int(case_id.split("-")[1])
        self.current_row = self.test[idx]
        self.case_var.set(case_id)
        for code in self.features:
            self.ev_vars[code].set(str(self.current_row["x"][code]))
        self.run_inference()

    def run_inference(self) -> None:
        if not self.bn or not self.tree or not hasattr(self, "current_row"):
            return
        row = self.current_row
        bn_ev = {}
        dt_ev = {"age": row["x"]["age"], "sex": row["x"]["sex"]}
        for code in self.features:
            v = self.ev_vars[code].get()
            if v in ("0", "1"):
                bn_ev[code] = int(v)
                dt_ev[code] = int(v)

        hidden = [k for k in self.bn if k != "Disease" and k not in bn_ev]
        if self.order_var.get() == "reverse":
            hidden = list(reversed(hidden))

        posterior, z, trace, ms = infer(self.bn, "Disease", bn_ev, order=hidden)
        dt_res = predict(self.tree, dt_ev)

        self.case_meta_lbl.config(
            text=(
                f"病例：{row['id']} | 年龄：{row['age_raw']}（{row['x']['age']}） | 性别：{row['x']['sex']}\n"
                f"金标准：{self.labels[row['label']]} ({row['label']})"
            )
        )
        self.bn_meta_lbl.config(text=f"P(E)={z:.3e} | 消元={len(trace)}步 | 耗时={ms:.2f}ms")
        self._draw_bn_bars(posterior)

        self.trace_box.delete("1.0", tk.END)
        if not trace:
            self.trace_box.insert("1.0", "全部 18 项证据已观测，无需隐藏变量求和消元，直接按疾病先验与各证据似然相乘后归一化。")
        else:
            lines = [f"隐藏变量消元顺序（{self.order_var.get()}）：{[s['variable'] for s in trace]}\n"]
            for step in trace[:6]:
                lines.append(f"- 消去 {step['variable']} ({self.features.get(step['variable'], '')}) | 输入因子={step['input_scopes']} | 乘积行数={step['product_rows']}")
                w_str = ", ".join(f"{r['values']}: {r['weight']:.4f}" for r in step["result"])
                lines.append(f"  求和后因子 {step['result_scope']} -> {w_str}")
            self.trace_box.insert("1.0", "\n".join(lines))

        sz = tree_size(self.tree)
        self.dt_summary_lbl.config(
            text=(
                f"预测结论：{self.labels[dt_res['label']]} | 置信度：{dt_res['confidence']:.3f}\n"
                f"覆盖叶样本：{dt_res['n']} | 未知回退：{'是' if dt_res['fallback'] else '否'}\n"
                f"树规模：{sz['nodes']} 节点 / {sz['leaves']} 叶 / 深 {sz['depth']}"
            )
        )
        self.dt_path_box.delete("1.0", tk.END)
        path_lines = []
        for i, s in enumerate(dt_res["path"], 1):
            fname = self.features.get(s["feature"], s["feature"])
            tag = " [未知回退]" if s["fallback"] else ""
            path_lines.append(f"{i}. {s['feature']} ({fname}) = {s['value']}{tag}")
        path_lines.append(f"\n叶节点类别分布：{ {self.labels[k]: v for k, v in dt_res['counts'].items()} }")
        self.dt_path_box.insert("1.0", "\n".join(path_lines))

        self.diff_box.delete("1.0", tk.END)
        diff_lines = [f"{name:<28} {prob:.4f}" for name, prob in row.get("diff", [])]
        self.diff_box.insert("1.0", "\n".join(diff_lines) if diff_lines else "无记录")

    def _draw_bn_bars(self, posterior) -> None:
        self.bn_canvas.delete("all")
        w = max(560, self.bn_canvas.winfo_width() or 600)
        for i, (code, prob) in enumerate(posterior):
            y = 14 + i * 34
            name = self.labels[code]
            self.bn_canvas.create_text(10, y + 11, text=name, anchor="w", font=("Microsoft YaHei", 9, "bold" if i == 0 else "normal"), fill=self.COLORS["text"])
            bar_x0 = 135
            bar_w = max(2, int((w - 220) * prob))
            color = self.COLORS["accent"] if i == 0 else "#94a3b8"
            self.bn_canvas.create_rectangle(bar_x0, y + 2, bar_x0 + w - 220, y + 20, fill="#f1f5f9", outline="#e2e8f0")
            self.bn_canvas.create_rectangle(bar_x0, y + 2, bar_x0 + bar_w, y + 20, fill=color, outline="")
            self.bn_canvas.create_text(bar_x0 + w - 210, y + 11, text=f"{prob * 100:6.2f}%", anchor="w", font=("Consolas", 9), fill=self.COLORS["text"])

    def run_evaluation(self) -> None:
        bn_eval = evaluate(self.test, self.labels, lambda x: infer(self.bn, "Disease", {k: x[k] for k in self.features})[0][0][0])
        pr_eval = evaluate(self.test, self.labels, lambda x: predict(self.tree, x)["label"])
        un_eval = evaluate(self.test, self.labels, lambda x: predict(self.baseline, x)["label"])
        sz_p = tree_size(self.tree)
        sz_u = tree_size(self.baseline)

        self.eval_lbl.config(
            text=f"贝叶斯网络：{bn_eval['accuracy']*100:.1f}% | 预剪枝ID3：{pr_eval['accuracy']*100:.1f}% | 未剪枝ID3：{un_eval['accuracy']*100:.1f}%"
        )
        names = ["急性心梗", "心绞痛", "肺栓塞", "心包炎", "反流病"]
        def pad_cjk(s: str, width: int, left: bool = False) -> str:
            cjk = sum(1 for ch in s if ord(ch) > 127)
            sp = " " * max(0, width - len(s) - cjk)
            return (s + sp) if left else (sp + s)

        lines = [
            f"1000 例留出集评估（训练 4000 例 / 测试 1000 例）",
            f"- 贝叶斯网络 (α={self.alpha_var.get()}): 准确率={bn_eval['accuracy']*100:.2f}% ({bn_eval['correct']}/1000), 耗时={bn_eval['elapsed_ms']}ms",
            f"- 预剪枝 ID3 (depth={self.depth_var.get()}, leaf={self.leaf_var.get()}): 准确率={pr_eval['accuracy']*100:.2f}%, 节点={sz_p['nodes']}, 叶={sz_p['leaves']}, 耗时={pr_eval['elapsed_ms']}ms",
            f"- 未剪枝 ID3 (depth=None, leaf=1): 准确率={un_eval['accuracy']*100:.2f}%, 节点={sz_u['nodes']}, 叶={sz_u['leaves']}, 耗时={un_eval['elapsed_ms']}ms\n",
        ]
        for title, ev in [("贝叶斯网络混淆矩阵", bn_eval), ("预剪枝 ID3 混淆矩阵", pr_eval), ("未剪枝 ID3 混淆矩阵", un_eval)]:
            lines.append(title + "（行=金标准，列=预测）")
            lines.append(" " * 12 + " ".join(pad_cjk(n, 9) for n in names))
            for idx, row in enumerate(ev["matrix"]):
                lines.append(pad_cjk(names[idx], 12, left=True) + " ".join(f"{v:>9}" for v in row))
            lines.append("")

        self.eval_box.delete("1.0", tk.END)
        self.eval_box.insert("1.0", "\n".join(lines))

        self.rules_box.delete("1.0", tk.END)
        r_lines = [f"预剪枝 ID3 提取规则（共 {len(rules(self.tree))} 条）\n"]
        for i, r in enumerate(rules(self.tree), 1):
            cond = " AND ".join(f"{self.features.get(f, f)}={v}" for f, v in r["conditions"])
            r_lines.append(f"{i}. IF {cond}\n   THEN {self.labels[r['label']]} (覆盖={r['n']}, 置信度={r['confidence']:.3f})\n")
        self.rules_box.insert("1.0", "\n".join(r_lines))


def main() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    ChestDiagnosisApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
