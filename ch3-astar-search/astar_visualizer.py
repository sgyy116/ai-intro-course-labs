"""A* 图搜索与路径规划可视化器（Python 标准库 Tkinter 实现）。

支持两类经典人工智能搜索任务：
1. 二维网格路径规划（含平地、泥地加权地形、障碍墙、4/8 邻域及多启发式对比）
2. 八数码问题（对比错位数 h1 与曼哈顿距离 h2 两种可采纳启发式）
"""

from __future__ import annotations

import ctypes
import heapq
import math
import random
import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk
from typing import Dict, List, Optional, Tuple


# DeepSeek 示例中的 8x8 网格地图（0=可通行，1=障碍物）
DEEPSEEK_GRID = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 0, 1, 0],
    [0, 0, 0, 0, 1, 0, 1, 0],
    [0, 1, 1, 0, 0, 0, 1, 0],
    [0, 0, 1, 0, 1, 1, 1, 0],
    [0, 0, 0, 0, 1, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1, 0, 0, 0],
]


@dataclass
class SearchFrame:
    current: Optional[Tuple[int, int]]
    open_items: List[Tuple[Tuple[int, int], float, float, float]]  # (node, g, h, f)
    closed_nodes: List[Tuple[int, int]]
    path: Optional[List[Tuple[int, int]]]
    message: str
    done: bool = False
    cost: Optional[float] = None


@dataclass
class SearchResult:
    algorithm: str
    heuristic: str
    found: bool
    expanded: int
    open_peak: int
    steps: Optional[int]
    cost: Optional[float]
    path: Optional[List[Tuple[int, int]]]
    frames: List[SearchFrame]


def grid_heuristic(
    a: Tuple[int, int],
    b: Tuple[int, int],
    kind: str,
    allow_diag: bool = False,
) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    if kind == "zero":
        return 0.0
    if kind == "euclid":
        return math.hypot(dx, dy)
    if kind == "weighted5":
        base = (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy) if allow_diag else (dx + dy)
        return 5.0 * base
    if kind == "weighted1_5":
        base = (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy) if allow_diag else (dx + dy)
        return 1.5 * base
    # 默认 manhattan（8 方向时使用对角/Octile 距离保持可采纳性）
    if allow_diag:
        return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)
    return float(dx + dy)


def run_grid_search(
    grid: List[List[int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    algorithm: str = "astar",
    heuristic: str = "manhattan",
    allow_diag: bool = False,
    record_frames: bool = True,
) -> SearchResult:
    """在二维网格上运行图搜索（grid 值：0=平地代价1，1=墙，5=泥地代价5）。"""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0

    def cell_cost(pos: Tuple[int, int]) -> float:
        return 5.0 if grid[pos[0]][pos[1]] == 5 else 1.0

    def neighbors(pos: Tuple[int, int]) -> List[Tuple[Tuple[int, int], float]]:
        r, c = pos
        dirs4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        out: List[Tuple[Tuple[int, int], float]] = []
        for dr, dc in dirs4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != 1:
                out.append(((nr, nc), cell_cost((nr, nc))))
        if allow_diag:
            dirs_d = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
            for dr, dc in dirs_d:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != 1:
                    # 防止贴墙穿角
                    if grid[r + dr][c] == 1 or grid[r][c + dc] == 1:
                        continue
                    step_mult = math.sqrt(2)
                    out.append(((nr, nc), step_mult * cell_cost((nr, nc))))
        return out

    def h_val(pos: Tuple[int, int]) -> float:
        if algorithm in ("bfs", "dfs", "ucs"):
            return 0.0
        return grid_heuristic(pos, goal, heuristic, allow_diag=allow_diag)

    def sort_key(pos: Tuple[int, int], g_v: float) -> float:
        if algorithm == "ucs":
            return g_v
        if algorithm == "greedy":
            return h_val(pos)
        return g_v + h_val(pos)

    g_score: Dict[Tuple[int, int], float] = {start: 0.0}
    parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    closed: set[Tuple[int, int]] = set()
    closed_order: List[Tuple[int, int]] = []
    seen_unweighted: set[Tuple[int, int]] = {start}

    # BFS/DFS 用列表队列/栈，其他用二叉堆
    if algorithm in ("bfs", "dfs"):
        open_seq: List[Tuple[int, int]] = [start]
        open_heap: List[Tuple[float, int, Tuple[int, int]]] = []
    else:
        open_seq = []
        open_heap = [(sort_key(start, 0.0), 0, start)]

    open_active: Dict[Tuple[int, int], float] = {start: 0.0}
    counter = 1
    expanded = 0
    open_peak = 1
    frames: List[SearchFrame] = []

    def make_open_snapshot() -> List[Tuple[Tuple[int, int], float, float, float]]:
        items = []
        for node, gv in open_active.items():
            hv = h_val(node)
            items.append((node, gv, hv, gv + hv))
        if algorithm == "greedy":
            items.sort(key=lambda x: x[2])
        elif algorithm == "ucs":
            items.sort(key=lambda x: x[1])
        elif algorithm == "astar":
            items.sort(key=lambda x: x[3])
        return items

    if record_frames:
        frames.append(
            SearchFrame(
                current=None,
                open_items=make_open_snapshot(),
                closed_nodes=[],
                path=None,
                message=f"初始化：将起点 {start} 放入 Open 表。",
            )
        )

    while (open_seq if algorithm in ("bfs", "dfs") else open_heap):
        if algorithm == "bfs":
            cur = open_seq.pop(0)
        elif algorithm == "dfs":
            cur = open_seq.pop()
        else:
            _, _, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue

        open_active.pop(cur, None)
        closed.add(cur)
        closed_order.append(cur)
        expanded += 1

        if cur == goal:
            path: List[Tuple[int, int]] = []
            p: Optional[Tuple[int, int]] = cur
            while p is not None:
                path.append(p)
                p = parent.get(p)
            path.reverse()
            total_cost = g_score[goal]
            if record_frames:
                frames.append(
                    SearchFrame(
                        current=cur,
                        open_items=make_open_snapshot(),
                        closed_nodes=list(closed_order),
                        path=path,
                        message=(
                            f"取出终点 {cur}：找到路径，共 {len(path) - 1} 步，"
                            f"总代价 {total_cost:.2f}，展开 {expanded} 个节点。"
                        ),
                        done=True,
                        cost=total_cost,
                    )
                )
            return SearchResult(
                algorithm=algorithm,
                heuristic=heuristic,
                found=True,
                expanded=expanded,
                open_peak=open_peak,
                steps=len(path) - 1,
                cost=total_cost,
                path=path,
                frames=frames,
            )

        added = 0
        for nb, edge_cost in neighbors(cur):
            if algorithm in ("bfs", "dfs"):
                if nb in seen_unweighted:
                    continue
                seen_unweighted.add(nb)
                g_score[nb] = g_score[cur] + edge_cost
                parent[nb] = cur
                open_seq.append(nb)
                open_active[nb] = g_score[nb]
                added += 1
            else:
                if nb in closed:
                    continue
                tentative_g = g_score[cur] + edge_cost
                if tentative_g < g_score.get(nb, float("inf")):
                    g_score[nb] = tentative_g
                    parent[nb] = cur
                    open_active[nb] = tentative_g
                    heapq.heappush(open_heap, (sort_key(nb, tentative_g), counter, nb))
                    counter += 1
                    added += 1

        if len(open_active) > open_peak:
            open_peak = len(open_active)

        if record_frames:
            frames.append(
                SearchFrame(
                    current=cur,
                    open_items=make_open_snapshot(),
                    closed_nodes=list(closed_order),
                    path=None,
                    message=(
                        f"展开 {cur}（g={g_score[cur]:.1f}, h={h_val(cur):.1f}）"
                        f"→ 移入 Closed，更新 {added} 个邻居。"
                    ),
                )
            )

    if record_frames:
        frames.append(
            SearchFrame(
                current=None,
                open_items=[],
                closed_nodes=list(closed_order),
                path=None,
                message="Open 表为空，起点到终点无可达路径。",
                done=True,
            )
        )

    return SearchResult(
        algorithm=algorithm,
        heuristic=heuristic,
        found=False,
        expanded=expanded,
        open_peak=open_peak,
        steps=None,
        cost=None,
        path=None,
        frames=frames,
    )


def make_preset_grid(name: str, seed: int = 42) -> Tuple[List[List[int]], Tuple[int, int], Tuple[int, int]]:
    if name == "deepseek":
        return [row[:] for row in DEEPSEEK_GRID], (0, 0), (7, 7)

    rows, cols = 16, 28
    grid = [[0] * cols for _ in range(rows)]
    if name == "u_trap":
        start, goal = (7, 2), (8, cols - 3)
        gy, gx = goal
        wx = gx - 5
        for y in range(max(0, gy - 4), min(rows, gy + 5)):
            grid[y][wx] = 1
            if y in (gy - 4, gy + 4):
                for x in range(wx, min(cols, wx + 6)):
                    grid[y][x] = 1
        return grid, start, goal

    if name == "mud_shortcut":
        start, goal = (7, 2), (7, cols - 3)
        for x in range(5, cols - 4):
            if (7, x) not in (start, goal):
                grid[7][x] = 5
        return grid, start, goal

    # random_weighted
    rng = random.Random(seed)
    start, goal = (7, 1), (8, cols - 2)
    for r in range(rows):
        for c in range(cols):
            if (r, c) in (start, goal):
                continue
            v = rng.random()
            if v < 0.18:
                grid[r][c] = 1
            elif v < 0.28:
                grid[r][c] = 5
    # 清理起终点四邻域，确保出生点不被封死
    for sr, sc in (start, goal):
        grid[sr][sc] = 0
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = sr + dr, sc + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                grid[nr][nc] = 0
    # 若不连通，打通一条通路
    if not run_grid_search(grid, start, goal, "bfs", record_frames=False).found:
        r, c = start
        while c != goal[1]:
            grid[r][c] = 0
            c += 1 if c < goal[1] else -1
        while r != goal[0]:
            grid[r][c] = 0
            r += 1 if r < goal[0] else -1
        grid[goal[0]][goal[1]] = 0
    return grid, start, goal


# ================= 八数码 A* 求解 =================

PUZZLE_GOAL = "123456780"


def puzzle_h1(state: str) -> int:
    return sum(1 for i, ch in enumerate(state) if ch != "0" and ch != PUZZLE_GOAL[i])


def puzzle_h2(state: str) -> int:
    dist = 0
    for i, ch in enumerate(state):
        if ch == "0":
            continue
        gi = PUZZLE_GOAL.index(ch)
        dist += abs(i // 3 - gi // 3) + abs(i % 3 - gi % 3)
    return dist


def puzzle_neighbors(state: str) -> List[str]:
    b = state.index("0")
    r, c = divmod(b, 3)
    out = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            ni = nr * 3 + nc
            lst = list(state)
            lst[b], lst[ni] = lst[ni], lst[b]
            out.append("".join(lst))
    return out


def solve_eight_puzzle(initial: str, h_mode: str = "h2") -> Tuple[bool, List[str], int, int]:
    """用 A* 求解八数码问题，返回 (成功与否, 状态路径, 展开节点数, Open 峰值)。"""
    h_fn = puzzle_h1 if h_mode == "h1" else puzzle_h2
    open_heap: List[Tuple[int, int, int, str]] = [(h_fn(initial), 0, 0, initial)]
    best_g: Dict[str, int] = {initial: 0}
    parent: Dict[str, Optional[str]] = {initial: None}
    closed: set[str] = set()
    counter = 1
    expanded = 0
    peak = 1

    while open_heap and expanded < 50000:
        _, g, _, state = heapq.heappop(open_heap)
        if state in closed:
            continue
        closed.add(state)
        expanded += 1
        if state == PUZZLE_GOAL:
            path = []
            cur: Optional[str] = state
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return True, path, expanded, peak

        for nb in puzzle_neighbors(state):
            if nb in closed:
                continue
            ng = g + 1
            if ng < best_g.get(nb, 10**9):
                best_g[nb] = ng
                parent[nb] = state
                heapq.heappush(open_heap, (ng + h_fn(nb), ng, counter, nb))
                counter += 1
        if len(open_heap) > peak:
            peak = len(open_heap)

    return False, [], expanded, peak


# ================= Tkinter 可视化界面 =================

class AStarApp:
    COLORS = {
        "bg": "#f8fafc",
        "panel": "#ffffff",
        "border": "#cbd5e1",
        "free": "#ffffff",
        "wall": "#334155",
        "mud": "#fef3c7",
        "closed": "#dbeafe",
        "open": "#fde68a",
        "path": "#0284c7",
        "current": "#f97316",
        "start": "#16a34a",
        "goal": "#dc2626",
        "text": "#0f172a",
        "muted": "#64748b",
    }

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("A* 图搜索与路径规划可视化器")
        self.root.geometry("1420x860+20+20")
        self.root.configure(bg=self.COLORS["bg"])

        self.grid_data, self.start, self.goal = make_preset_grid("u_trap")
        self.algo_var = tk.StringVar(value="astar")
        self.heur_var = tk.StringVar(value="manhattan")
        self.diag_var = tk.BooleanVar(value=False)
        self.tool_var = tk.StringVar(value="wall")
        self.preset_var = tk.StringVar(value="u_trap")
        self.speed_var = tk.IntVar(value=45)

        self.result: Optional[SearchResult] = None
        self.frame_idx = 0
        self.playing = False
        self.after_id: Optional[str] = None
        self.cell_size = 28

        # 八数码状态
        self.pz_init = "724506831"
        self.pz_path: List[str] = [self.pz_init]
        self.pz_idx = 0
        self.pz_mode = tk.StringVar(value="h2")

        self._build_ui()
        self.recompute()

    def _build_ui(self) -> None:
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        tab_grid = tk.Frame(notebook, bg=self.COLORS["bg"])
        tab_pz = tk.Frame(notebook, bg=self.COLORS["bg"])
        notebook.add(tab_grid, text="二维网格路径规划")
        notebook.add(tab_pz, text="八数码问题求解")

        self._build_grid_tab(tab_grid)
        self._build_puzzle_tab(tab_pz)

    def _build_grid_tab(self, parent: tk.Frame) -> None:
        left = tk.Frame(parent, width=285, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8), pady=4)
        left.pack_propagate(False)

        mid = tk.Frame(parent, bg=self.COLORS["bg"])
        mid.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=4)

        right = tk.Frame(parent, width=410, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0), pady=4)
        right.pack_propagate(False)

        # 左栏控件
        tk.Label(left, text="算法选择", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"], fg=self.COLORS["text"]).pack(anchor="w", padx=10, pady=(6, 2))
        for val, text in [
            ("astar", "A* (f = g + h)"),
            ("ucs", "UCS (h = 0, 只按 g)"),
            ("greedy", "贪心最佳优先 (只按 h)"),
            ("bfs", "BFS (广度优先)"),
            ("dfs", "DFS (深度优先)"),
        ]:
            tk.Radiobutton(
                left, text=text, variable=self.algo_var, value=val,
                command=self.recompute, bg=self.COLORS["panel"], anchor="w", pady=0
            ).pack(fill=tk.X, padx=10)

        tk.Label(left, text="启发式函数 h", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"], fg=self.COLORS["text"]).pack(anchor="w", padx=10, pady=(6, 2))
        for val, text in [
            ("manhattan", "曼哈顿距离 (可采纳)"),
            ("euclid", "欧几里得距离 (可采纳)"),
            ("weighted1_5", "加权 1.5× (次优加速)"),
            ("weighted5", "夸大 5× (不可采纳)"),
            ("zero", "零启发式 h = 0"),
        ]:
            tk.Radiobutton(
                left, text=text, variable=self.heur_var, value=val,
                command=self.recompute, bg=self.COLORS["panel"], anchor="w", pady=0
            ).pack(fill=tk.X, padx=10)

        tk.Checkbutton(
            left, text="允许 8 方向移动（对角线）", variable=self.diag_var,
            command=self.recompute, bg=self.COLORS["panel"], pady=1
        ).pack(anchor="w", padx=10, pady=(4, 2))

        tk.Label(left, text="预设地图", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"], fg=self.COLORS["text"]).pack(anchor="w", padx=10, pady=(6, 2))
        for val, text in [
            ("u_trap", "U 形陷阱 (28×16)"),
            ("mud_shortcut", "泥地捷径 (28×16)"),
            ("deepseek", "DeepSeek 8×8 示例"),
            ("random", "随机带权迷宫"),
        ]:
            tk.Button(left, text=text, command=lambda v=val: self.load_preset(v), relief=tk.GROOVE, pady=1).pack(fill=tk.X, padx=10, pady=1)

        tk.Label(left, text="画笔工具（左键绘制）", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"], fg=self.COLORS["text"]).pack(anchor="w", padx=10, pady=(6, 2))
        tool_frame = tk.Frame(left, bg=self.COLORS["panel"])
        tool_frame.pack(fill=tk.X, padx=10)
        for idx, (val, text) in enumerate([("wall", "障碍"), ("mud", "泥地(5)"), ("erase", "平地"), ("start", "起点"), ("goal", "终点")]):
            tk.Radiobutton(
                tool_frame, text=text, variable=self.tool_var, value=val,
                indicatoron=False, width=6
            ).grid(row=idx // 3, column=idx % 3, padx=2, pady=2, sticky="ew")

        # 中央画布与底栏回放控制
        self.canvas = tk.Canvas(mid, bg=self.COLORS["bg"], highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_click)

        ctrl = tk.Frame(mid, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        ctrl.pack(fill=tk.X, padx=6, pady=(0, 4))
        tk.Button(ctrl, text="重置", command=self.reset_play).pack(side=tk.LEFT, padx=4, pady=6)
        tk.Button(ctrl, text="上一步", command=self.prev_step).pack(side=tk.LEFT, padx=4, pady=6)
        self.play_btn = tk.Button(ctrl, text="播放", command=self.toggle_play, width=6)
        self.play_btn.pack(side=tk.LEFT, padx=4, pady=6)
        tk.Button(ctrl, text="下一步", command=self.next_step).pack(side=tk.LEFT, padx=4, pady=6)
        tk.Button(ctrl, text="跳至结果", command=self.jump_end).pack(side=tk.LEFT, padx=4, pady=6)
        tk.Label(ctrl, text="间隔(ms)", bg=self.COLORS["panel"]).pack(side=tk.LEFT, padx=(10, 2))
        tk.Scale(ctrl, from_=15, to=250, orient=tk.HORIZONTAL, variable=self.speed_var, showvalue=True, length=110, bg=self.COLORS["panel"], highlightthickness=0).pack(side=tk.LEFT)
        self.step_lbl = tk.Label(ctrl, text="", bg=self.COLORS["panel"], fg=self.COLORS["muted"])
        self.step_lbl.pack(side=tk.RIGHT, padx=8)

        # 右栏：统计、Open/Closed 表与对比
        tk.Label(right, text="当前运行状态", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=10, pady=(8, 2))
        self.stat_lbl = tk.Label(right, text="", justify=tk.LEFT, anchor="w", font=("Microsoft YaHei", 9), bg=self.COLORS["panel"], fg=self.COLORS["text"])
        self.stat_lbl.pack(fill=tk.X, padx=10, pady=2)

        tk.Label(right, text="Open 表前 6 项（按 f=g+h 排序）", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=10, pady=(6, 2))
        self.open_box = tk.Text(right, height=7, font=("Consolas", 9), bg="#f1f5f9", relief=tk.FLAT)
        self.open_box.pack(fill=tk.X, padx=10)

        tk.Label(right, text="Closed 表最近 6 项", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=10, pady=(6, 2))
        self.closed_box = tk.Text(right, height=6, font=("Consolas", 9), bg="#f1f5f9", relief=tk.FLAT)
        self.closed_box.pack(fill=tk.X, padx=10)

        tk.Label(right, text="同地图算法对比", font=("Microsoft YaHei", 9, "bold"), bg=self.COLORS["panel"]).pack(anchor="w", padx=10, pady=(6, 2))
        self.cmp_box = tk.Text(right, height=8, font=("Consolas", 9), bg="#f1f5f9", relief=tk.FLAT, wrap=tk.NONE)
        self.cmp_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))

    def _build_puzzle_tab(self, parent: tk.Frame) -> None:
        top = tk.Frame(parent, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        top.pack(fill=tk.X, padx=10, pady=8)
        tk.Label(top, text="启发式函数：", bg=self.COLORS["panel"]).pack(side=tk.LEFT, padx=8, pady=8)
        tk.Radiobutton(top, text="h2 曼哈顿距离", variable=self.pz_mode, value="h2", bg=self.COLORS["panel"]).pack(side=tk.LEFT)
        tk.Radiobutton(top, text="h1 错位棋子数", variable=self.pz_mode, value="h1", bg=self.COLORS["panel"]).pack(side=tk.LEFT, padx=6)
        tk.Button(top, text="A* 求解", command=self.solve_puzzle).pack(side=tk.LEFT, padx=8)
        tk.Button(top, text="随机出题", command=self.shuffle_puzzle).pack(side=tk.LEFT, padx=4)
        tk.Button(top, text="上一步", command=lambda: self.step_puzzle(-1)).pack(side=tk.LEFT, padx=4)
        tk.Button(top, text="下一步", command=lambda: self.step_puzzle(1)).pack(side=tk.LEFT, padx=4)

        body = tk.Frame(parent, bg=self.COLORS["bg"])
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
        self.pz_canvas = tk.Canvas(body, width=320, height=320, bg=self.COLORS["panel"], highlightbackground=self.COLORS["border"], highlightthickness=1)
        self.pz_canvas.pack(side=tk.LEFT, padx=(0, 16), anchor="n")
        self.pz_info = tk.Label(body, text="", justify=tk.LEFT, font=("Microsoft YaHei", 11), bg=self.COLORS["bg"])
        self.pz_info.pack(side=tk.LEFT, anchor="n", pady=12)
        self.draw_puzzle()

    def load_preset(self, name: str) -> None:
        self.stop_play()
        self.preset_var.set(name)
        seed = random.randint(1, 9999) if name == "random" else 42
        self.grid_data, self.start, self.goal = make_preset_grid(name, seed=seed)
        self.recompute()

    def recompute(self) -> None:
        self.stop_play()
        self.result = run_grid_search(
            self.grid_data,
            self.start,
            self.goal,
            algorithm=self.algo_var.get(),
            heuristic=self.heur_var.get(),
            allow_diag=self.diag_var.get(),
            record_frames=True,
        )
        self.frame_idx = len(self.result.frames) - 1
        self.update_compare()
        self.render()

    def update_compare(self) -> None:
        diag = self.diag_var.get()
        cases = [
            ("BFS", "bfs", "zero"),
            ("UCS(h=0)", "ucs", "zero"),
            ("贪心(曼哈顿)", "greedy", "manhattan"),
            ("A*(曼哈顿)", "astar", "manhattan"),
            ("A*(欧氏)", "astar", "euclid"),
            ("A*(5×夸大)", "astar", "weighted5"),
        ]
        lines = ["算法         展开  峰值   代价"]
        lines.append("-" * 31)
        for label, alg, heu in cases:
            r = run_grid_search(self.grid_data, self.start, self.goal, alg, heu, allow_diag=diag, record_frames=False)
            cost_s = f"{r.cost:.1f}" if r.found and r.cost is not None else "无解"
            cjk = sum(1 for ch in label if ord(ch) > 127)
            pad_n = max(1, 12 - len(label) - cjk)
            lines.append(f"{label}{' ' * pad_n} {r.expanded:>4}  {r.open_peak:>4}  {cost_s:>5}")
        self.cmp_box.delete("1.0", tk.END)
        self.cmp_box.insert("1.0", "\n".join(lines))

    def on_canvas_click(self, event: tk.Event) -> None:
        rows = len(self.grid_data)
        cols = len(self.grid_data[0])
        c = (event.x - 12) // self.cell_size
        r = (event.y - 12) // self.cell_size
        if not (0 <= r < rows and 0 <= c < cols):
            return
        tool = self.tool_var.get()
        if tool == "start":
            if (r, c) != self.goal:
                self.start = (r, c)
                self.grid_data[r][c] = 0
        elif tool == "goal":
            if (r, c) != self.start:
                self.goal = (r, c)
                self.grid_data[r][c] = 0
        elif (r, c) not in (self.start, self.goal):
            self.grid_data[r][c] = 1 if tool == "wall" else 5 if tool == "mud" else 0
        self.recompute()

    def reset_play(self) -> None:
        self.stop_play()
        self.frame_idx = 0
        self.render()

    def prev_step(self) -> None:
        self.stop_play()
        if self.frame_idx > 0:
            self.frame_idx -= 1
            self.render()

    def next_step(self) -> None:
        self.stop_play()
        if self.result and self.frame_idx < len(self.result.frames) - 1:
            self.frame_idx += 1
            self.render()

    def jump_end(self) -> None:
        self.stop_play()
        if self.result:
            self.frame_idx = len(self.result.frames) - 1
            self.render()

    def toggle_play(self) -> None:
        if self.playing:
            self.stop_play()
        else:
            if self.result and self.frame_idx >= len(self.result.frames) - 1:
                self.frame_idx = 0
            self.playing = True
            self.play_btn.config(text="暂停")
            self._tick()

    def stop_play(self) -> None:
        self.playing = False
        self.play_btn.config(text="播放")
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def _tick(self) -> None:
        if not self.playing or not self.result:
            return
        if self.frame_idx < len(self.result.frames) - 1:
            self.frame_idx += 1
            self.render()
            self.after_id = self.root.after(self.speed_var.get(), self._tick)
        else:
            self.stop_play()

    def render(self) -> None:
        if not self.result:
            return
        frame = self.result.frames[self.frame_idx]
        rows = len(self.grid_data)
        cols = len(self.grid_data[0])
        self.cell_size = 46 if rows <= 10 else 23
        sz = self.cell_size
        pad = 12

        self.canvas.delete("all")
        open_set = {item[0] for item in frame.open_items}
        closed_set = set(frame.closed_nodes)

        for r in range(rows):
            for c in range(cols):
                x1, y1 = pad + c * sz, pad + r * sz
                x2, y2 = x1 + sz, y1 + sz
                val = self.grid_data[r][c]
                fill = self.COLORS["free"]
                if val == 1:
                    fill = self.COLORS["wall"]
                elif val == 5:
                    fill = self.COLORS["mud"]
                if (r, c) in closed_set and val != 1:
                    fill = self.COLORS["closed"]
                if (r, c) in open_set and val != 1:
                    fill = self.COLORS["open"]
                if (r, c) == self.start:
                    fill = self.COLORS["start"]
                elif (r, c) == self.goal:
                    fill = self.COLORS["goal"]
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline=self.COLORS["border"])
                if val == 5 and (r, c) not in (self.start, self.goal):
                    self.canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text="5", fill="#b45309", font=("Consolas", max(8, sz // 3)))

        if frame.path:
            pts = []
            for r, c in frame.path:
                pts.extend([pad + c * sz + sz / 2, pad + r * sz + sz / 2])
            if len(pts) >= 4:
                self.canvas.create_line(*pts, fill=self.COLORS["path"], width=max(3, sz // 5), capstyle=tk.ROUND, joinstyle=tk.ROUND)

        if frame.current and not frame.done:
            r, c = frame.current
            x1, y1 = pad + c * sz + 2, pad + r * sz + 2
            self.canvas.create_rectangle(x1, y1, x1 + sz - 4, y1 + sz - 4, outline=self.COLORS["current"], width=2.5)

        total_frames = len(self.result.frames) - 1
        self.step_lbl.config(text=f"帧 {self.frame_idx} / {total_frames}")
        steps_txt = str(len(frame.path) - 1) if frame.path else "—"
        cost_txt = f"{frame.cost:.2f}" if frame.cost is not None else "—"
        self.stat_lbl.config(
            text=(
                f"已展开：{len(frame.closed_nodes)}   Open 大小：{len(frame.open_items)}\n"
                f"路径步数：{steps_txt}   路径代价：{cost_txt}\n"
                f"{frame.message}"
            ),
            wraplength=355,
        )

        self.open_box.delete("1.0", tk.END)
        open_lines = [f"{str(n):<8} g={g:<5.1f} h={h:<5.1f} f={f:<5.1f}" for n, g, h, f in frame.open_items[:6]]
        self.open_box.insert("1.0", "\n".join(open_lines) if open_lines else "（空）")

        self.closed_box.delete("1.0", tk.END)
        closed_lines = [str(n) for n in frame.closed_nodes[-6:][::-1]]
        self.closed_box.insert("1.0", "\n".join(closed_lines) if closed_lines else "（空）")

    # ---------- 八数码交互 ----------
    def shuffle_puzzle(self) -> None:
        s = PUZZLE_GOAL
        for _ in range(36):
            s = random.choice(puzzle_neighbors(s))
        self.pz_init = s
        self.pz_path = [s]
        self.pz_idx = 0
        self.draw_puzzle()

    def solve_puzzle(self) -> None:
        ok, path, exp, peak = solve_eight_puzzle(self.pz_init, self.pz_mode.get())
        if ok:
            self.pz_path = path
            self.pz_idx = 0
            self.pz_info.config(
                text=f"求解成功（{self.pz_mode.get()}）\n最短步数：{len(path) - 1}\n展开节点：{exp}\nOpen 峰值：{peak}"
            )
        else:
            self.pz_info.config(text="超出展开上限，未找到解。")
        self.draw_puzzle()

    def step_puzzle(self, delta: int) -> None:
        nxt = self.pz_idx + delta
        if 0 <= nxt < len(self.pz_path):
            self.pz_idx = nxt
            self.draw_puzzle()

    def draw_puzzle(self) -> None:
        state = self.pz_path[self.pz_idx]
        self.pz_canvas.delete("all")
        cell = 92
        pad = 22
        for i, ch in enumerate(state):
            r, c = divmod(i, 3)
            x1, y1 = pad + c * cell, pad + r * cell
            x2, y2 = x1 + cell - 6, y1 + cell - 6
            if ch == "0":
                self.pz_canvas.create_rectangle(x1, y1, x2, y2, fill="#f1f5f9", outline="#e2e8f0")
            else:
                self.pz_canvas.create_rectangle(x1, y1, x2, y2, fill="#dbeafe", outline="#3b82f6", width=1.5)
                self.pz_canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=ch, font=("Microsoft YaHei", 22, "bold"), fill="#1e293b")


def main() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    AStarApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
