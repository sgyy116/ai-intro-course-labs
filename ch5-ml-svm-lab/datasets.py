"""生成金属零件表面缺陷二维检测数据集及课程基准数据集（同心环与 0/1 字形）。"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple


def make_metal_parts_dataset(seed: int = 20261215) -> dict:
    """金属零件表面缺陷筛查（凹痕面积 x1 × 纹理粗糙度 x2）。

    - 负类 (-1): 合格零件，集中在工艺中心区 (x1, x2) 近似椭圆内，含少量噪声与边界样本。
    - 正类 (+1): 疑似缺陷零件，分布在外围环带与局部重度划痕区。
    """
    rng = random.Random(seed)
    train_x: List[Tuple[float, float]] = []
    train_y: List[int] = []
    test_x: List[Tuple[float, float]] = []
    test_y: List[int] = []

    def gen_samples(n_ok: int, n_def: int) -> Tuple[List[Tuple[float, float]], List[int]]:
        pts, lbls = [], []
        for _ in range(n_ok):
            ang = rng.uniform(0, 2 * math.pi)
            rad = rng.uniform(0.0, 0.42) ** 0.65 * 0.46
            x1 = max(0.02, min(0.98, 0.48 + rad * math.cos(ang) + rng.gauss(0, 0.035)))
            x2 = max(0.02, min(0.98, 0.48 + rad * 0.85 * math.sin(ang) + rng.gauss(0, 0.035)))
            pts.append((round(x1, 4), round(x2, 4)))
            lbls.append(-1)

        for i in range(n_def):
            if i < int(n_def * 0.72):
                # 环形外围超差区
                ang = rng.uniform(0, 2 * math.pi)
                rad = rng.uniform(0.36, 0.49)
                x1 = max(0.02, min(0.98, 0.48 + rad * math.cos(ang) + rng.gauss(0, 0.035)))
                x2 = max(0.02, min(0.98, 0.48 + rad * 0.92 * math.sin(ang) + rng.gauss(0, 0.035)))
            else:
                # 右上角高粗糙度+大凹痕聚集区
                x1 = max(0.02, min(0.98, rng.gauss(0.80, 0.06)))
                x2 = max(0.02, min(0.98, rng.gauss(0.78, 0.06)))
            pts.append((round(x1, 4), round(x2, 4)))
            lbls.append(1)

        combined = list(zip(pts, lbls))
        rng.shuffle(combined)
        return [p for p, _ in combined], [l for _, l in combined]

    train_x, train_y = gen_samples(60, 60)
    test_x, test_y = gen_samples(20, 20)
    return {
        "name": "金属零件表面缺陷检测 (metal_parts)",
        "x_label": "归一化凹痕面积 x1",
        "y_label": "归一化纹理粗糙度 x2",
        "neg_name": "合格 (-1)",
        "pos_name": "疑似缺陷 (+1)",
        "train_x": train_x,
        "train_y": train_y,
        "test_x": test_x,
        "test_y": test_y,
    }


def make_rings_dataset(seed: int = 2026) -> dict:
    """非线性同心环基准（对应课程 ch5-ml rings 场景：30 训练 + 10 留出测试）。"""
    rng = random.Random(seed)

    def sample_ring(n_inner: int, n_outer: int):
        pts, lbls = [], []
        for _ in range(n_inner):
            a = rng.uniform(0, 2 * math.pi)
            r = rng.gauss(0.24, 0.04)
            pts.append((round(0.5 + r * math.cos(a), 4), round(0.5 + r * math.sin(a), 4)))
            lbls.append(-1)
        for _ in range(n_outer):
            a = rng.uniform(0, 2 * math.pi)
            r = rng.gauss(0.43, 0.04)
            pts.append((round(0.5 + r * math.cos(a), 4), round(0.5 + r * math.sin(a), 4)))
            lbls.append(1)
        comb = list(zip(pts, lbls))
        rng.shuffle(comb)
        return [p for p, _ in comb], [l for _, l in comb]

    tr_x, tr_y = sample_ring(15, 15)
    te_x, te_y = sample_ring(5, 5)
    return {
        "name": "非线性同心环对照 (rings)",
        "x_label": "坐标特征 x1",
        "y_label": "坐标特征 x2",
        "neg_name": "内环 (-1)",
        "pos_name": "外环 (+1)",
        "train_x": tr_x,
        "train_y": tr_y,
        "test_x": te_x,
        "test_y": te_y,
    }


def make_digits_dataset(seed: int = 2027) -> dict:
    """数字字形 0/1 二维墨迹特征基准（全部墨迹占比 × 外侧两列墨迹占比，30 训练 + 10 测试）。"""
    rng = random.Random(seed)

    def sample_digits(n0: int, n1: int):
        pts, lbls = [], []
        # 数字 0：全部墨迹偏高且外侧两列墨迹高
        for _ in range(n0):
            x1 = max(0.05, min(0.95, rng.gauss(0.48, 0.06)))
            x2 = max(0.05, min(0.95, rng.gauss(0.72, 0.07)))
            pts.append((round(x1, 4), round(x2, 4)))
            lbls.append(-1)
        # 数字 1：全部墨迹偏低且外侧两列墨迹极低
        for _ in range(n1):
            x1 = max(0.05, min(0.95, rng.gauss(0.24, 0.05)))
            x2 = max(0.05, min(0.95, rng.gauss(0.14, 0.06)))
            pts.append((round(x1, 4), round(x2, 4)))
            lbls.append(1)
        comb = list(zip(pts, lbls))
        rng.shuffle(comb)
        return [p for p, _ in comb], [l for _, l in comb]

    tr_x, tr_y = sample_digits(15, 15)
    te_x, te_y = sample_digits(5, 5)
    return {
        "name": "数字字形 0/1 墨迹特征 (digits_01)",
        "x_label": "全部墨迹占比 x1",
        "y_label": "外侧两列墨迹占比 x2",
        "neg_name": "数字 0 (-1)",
        "pos_name": "数字 1 (+1)",
        "train_x": tr_x,
        "train_y": tr_y,
        "test_x": te_x,
        "test_y": te_y,
    }


DATASETS: Dict[str, callable] = {
    "metal_parts": make_metal_parts_dataset,
    "rings": make_rings_dataset,
    "digits_01": make_digits_dataset,
}
