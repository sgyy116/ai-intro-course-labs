"""运行 A* 图搜索对照实验并截取可视化界面截图。"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from PIL import ImageGrab

from astar_visualizer import (
    AStarApp,
    DEEPSEEK_GRID,
    make_preset_grid,
    puzzle_h1,
    puzzle_h2,
    run_grid_search,
    solve_eight_puzzle,
)


def print_grid_experiments() -> None:
    presets = [
        ("DeepSeek 8x8 示例", "deepseek"),
        ("U 形陷阱 (28x16)", "u_trap"),
        ("泥地捷径 (28x16)", "mud_shortcut"),
        ("随机带权迷宫 (28x16, seed=42)", "random"),
    ]
    cases = [
        ("BFS", "bfs", "zero"),
        ("UCS (h=0)", "ucs", "zero"),
        ("贪心 (Manhattan)", "greedy", "manhattan"),
        ("A* (Manhattan)", "astar", "manhattan"),
        ("A* (Euclid)", "astar", "euclid"),
        ("A* (1.5x Weighted)", "astar", "weighted1_5"),
        ("A* (5x Exaggerated)", "astar", "weighted5"),
    ]

    for title, key in presets:
        grid, start, goal = make_preset_grid(key, seed=42)
        print(f"\n=== {title} | start={start} goal={goal} ===")
        for label, alg, heu in cases:
            r = run_grid_search(grid, start, goal, alg, heu, allow_diag=False, record_frames=False)
            print(
                f"{label:<22} found={r.found} expanded={r.expanded:<4} "
                f"open_peak={r.open_peak:<4} steps={r.steps} cost={r.cost}"
            )

    # 额外测试 DeepSeek 8x8 在 8 方向对角移动下的表现
    r8 = run_grid_search(DEEPSEEK_GRID, (0, 0), (7, 7), "astar", "manhattan", allow_diag=True, record_frames=False)
    print(f"\nDeepSeek 8x8 (8方向 A* Octile): expanded={r8.expanded}, steps={r8.steps}, cost={r8.cost:.3f}")
    r4 = run_grid_search(DEEPSEEK_GRID, (0, 0), (7, 7), "astar", "manhattan", allow_diag=False, record_frames=False)
    print(f"DeepSeek 8x8 (4方向 A* 节点数/步数): nodes={len(r4.path or [])}, steps={r4.steps}, path={r4.path}")


def print_puzzle_experiments() -> None:
    print("\n=== 八数码 A* 对比 (h1 错位数 vs h2 曼哈顿距离) ===")
    states = ["724506831", "867254301", "123405678"]
    for s in states:
        ok1, p1, exp1, pk1 = solve_eight_puzzle(s, "h1")
        ok2, p2, exp2, pk2 = solve_eight_puzzle(s, "h2")
        print(
            f"初态={s} (h1={puzzle_h1(s)}, h2={puzzle_h2(s)}) | "
            f"h1: ok={ok1} steps={len(p1)-1 if ok1 else None} exp={exp1} peak={pk1} | "
            f"h2: ok={ok2} steps={len(p2)-1 if ok2 else None} exp={exp2} peak={pk2}"
        )


def capture_gui_screenshot(out_path: Path) -> None:
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    app = AStarApp(root)
    app.load_preset("u_trap")
    app.algo_var.set("astar")
    app.heur_var.set("manhattan")
    app.recompute()
    root.update_idletasks()
    root.update()
    root.after(250)
    root.update()
    x = root.winfo_rootx()
    y = root.winfo_rooty()
    w = root.winfo_width()
    h = root.winfo_height()
    img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
    img.save(out_path)
    root.destroy()
    print(f"\nSaved screenshot: {out_path} ({w}x{h})")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="运行 A* 图搜索对照实验")
    parser.add_argument("--screenshot", action="store_true", help="截取 Tkinter 可视化界面到当前目录")
    args = parser.parse_args()

    print_grid_experiments()
    print_puzzle_experiments()
    if args.screenshot:
        out = Path(__file__).resolve().parent / "astar_ui.png"
        capture_gui_screenshot(out)
