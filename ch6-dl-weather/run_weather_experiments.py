"""运行第 6 章杭州 15:00 天气神经网络回测实验与 2027-01-15 15:00 跨月预测，并绘制训练与预测曲线图。"""

from __future__ import annotations

import csv
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nn_models import Adam, WeatherElmanRNN, WeatherMLP

DATA_CSV = Path(__file__).resolve().parent / "data" / "hangzhou_daily_15h.csv"
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def load_records(path: Path = DATA_CSV) -> dict[date, dict]:
    days = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = date.fromisoformat(row["date"])
            doy = d.timetuple().tm_yday
            rad = 2.0 * math.pi * doy / 365.25
            days[d] = {
                "date": d,
                "t_15": float(row["t_15"]),
                "u_15": float(row["u_15"]),
                "po_15": float(row["po_15"]),
                "ff_15": float(row["ff_15"]),
                "t_mean": float(row["t_mean"]),
                "u_mean": float(row["u_mean"]),
                "td_mean": float(row["td_mean"]),
                "sin_doy": math.sin(rad),
                "cos_doy": math.cos(rad),
            }
    return days


FEAT_KEYS = ["t_15", "u_15", "po_15", "ff_15", "t_mean", "u_mean", "td_mean", "sin_doy", "cos_doy"]
TARGET_KEYS = ["t_15", "u_15", "po_15", "ff_15"]


def build_short_windows(days: dict[date, dict], lookback: int, valid_start: date, blind_date: date):
    train_x, train_y, valid_x, valid_y, valid_dates = [], [], [], [], []
    blind_x, blind_y = None, None
    for target in sorted(days):
        if target > blind_date:
            continue
        hist_dates = [target - timedelta(days=k) for k in range(lookback, 0, -1)]
        if any(hd not in days for hd in hist_dates):
            continue
        x_seq = [[days[hd][k] for k in FEAT_KEYS] for hd in hist_dates]
        y_vec = [days[target][k] for k in TARGET_KEYS]
        if target == blind_date:
            blind_x = np.array([x_seq], dtype=np.float64)
            blind_y = np.array([y_vec], dtype=np.float64)
        elif target < valid_start:
            train_x.append(x_seq)
            train_y.append(y_vec)
        else:
            valid_x.append(x_seq)
            valid_y.append(y_vec)
            valid_dates.append(target)
    return (
        np.array(train_x, dtype=np.float64),
        np.array(train_y, dtype=np.float64),
        np.array(valid_x, dtype=np.float64),
        np.array(valid_y, dtype=np.float64),
        valid_dates,
        blind_x,
        blind_y,
    )


def train_short_model(model_kind: str, lookback: int, days: dict[date, dict], epochs: int = 80, seed: int = 42):
    valid_start = date(2025, 11, 1)
    blind_date = date(2026, 1, 15)
    x_tr, y_tr, x_va, y_va, va_dates, x_bl, y_bl = build_short_windows(days, lookback, valid_start, blind_date)

    # 只用训练集计算归一化尺度
    x_mean = x_tr.mean(axis=(0, 1), keepdims=True)
    x_std = np.maximum(x_tr.std(axis=(0, 1), keepdims=True), 1e-6)
    y_mean = y_tr.mean(axis=0, keepdims=True)
    y_std = np.maximum(y_tr.std(axis=0, keepdims=True), 1e-6)

    x_tr_n = (x_tr - x_mean) / x_std
    y_tr_n = (y_tr - y_mean) / y_std
    x_va_n = (x_va - x_mean) / x_std
    x_bl_n = (x_bl - x_mean) / x_std

    if model_kind == "mlp":
        x_tr_in = x_tr_n.reshape(len(x_tr_n), -1)
        x_va_in = x_va_n.reshape(len(x_va_n), -1)
        x_bl_in = x_bl_n.reshape(1, -1)
        model = WeatherMLP(x_tr_in.shape[1], (32, 16), 4, act="relu", seed=seed)
        lr = 0.003
    else:
        x_tr_in, x_va_in, x_bl_in = x_tr_n, x_va_n, x_bl_n
        model = WeatherElmanRNN(len(FEAT_KEYS), 16, 4, seed=seed)
        lr = 0.004

    opt = Adam(model.params(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    train_losses, val_maes_t = [], []

    for ep in range(epochs):
        perm = rng.permutation(len(x_tr_in))
        ep_loss = 0.0
        batches = 0
        for s in range(0, len(perm), 64):
            idx = perm[s : s + 64]
            _, cache = model.forward(x_tr_in[idx])
            loss, grads = model.backward(y_tr_n[idx], cache)
            opt.step(grads)
            ep_loss += loss
            batches += 1
        train_losses.append(ep_loss / max(1, batches))

        va_pred = model.predict(x_va_in) * y_std + y_mean
        val_maes_t.append(float(np.mean(np.abs(va_pred[:, 0] - y_va[:, 0]))))

    va_pred = model.predict(x_va_in) * y_std + y_mean
    bl_pred = (model.predict(x_bl_in) * y_std + y_mean)[0]
    base_va = x_va[:, -1, :4]
    base_bl = x_bl[0, -1, :4]

    mae_model = np.mean(np.abs(va_pred - y_va), axis=0)
    mae_base = np.mean(np.abs(base_va - y_va), axis=0)

    return {
        "name": f"{model_kind.upper()}-{lookback}",
        "train_n": len(x_tr),
        "valid_n": len(x_va),
        "valid_dates": va_dates,
        "valid_obs": y_va,
        "valid_pred": va_pred,
        "valid_base": base_va,
        "mae_model": mae_model,
        "mae_base": mae_base,
        "blind_obs": y_bl[0],
        "blind_pred": bl_pred,
        "blind_base": base_bl,
        "train_losses": train_losses,
        "val_maes_t": val_maes_t,
    }


def make_long_horizon_feature(days: dict[date, dict], issue_date: date, target_date: date) -> np.ndarray | None:
    if issue_date not in days:
        return None
    hist_all = [issue_date - timedelta(days=k) for k in range(13, -1, -1)]
    hist = [d for d in hist_all if d in days]
    if len(hist) < 10:
        return None
    t15 = [days[d]["t_15"] for d in hist]
    u15 = [days[d]["u_15"] for d in hist]
    po15 = [days[d]["po_15"] for d in hist]
    tdm = [days[d]["td_mean"] for d in hist]
    ff15 = [days[d]["ff_15"] for d in hist]

    tdoy = target_date.timetuple().tm_yday
    rad1 = 2.0 * math.pi * tdoy / 365.25
    rad2 = 4.0 * math.pi * tdoy / 365.25
    idoy = issue_date.timetuple().tm_yday
    irad = 2.0 * math.pi * idoy / 365.25

    return np.array(
        [
            math.sin(rad1), math.cos(rad1),
            math.sin(rad2), math.cos(rad2),
            math.sin(irad), math.cos(irad),
            float(np.mean(t15)), t15[-1], t15[-1] - t15[0],
            float(np.mean(u15)), u15[-1],
            float(np.mean(po15)), po15[-1],
            float(np.mean(tdm)),
            float(np.mean(ff15)),
        ],
        dtype=np.float64,
    )


def run_31day_forecast(days: dict[date, dict]):
    """构建跨月 31 天季节残差神经网络，验证 2025-11~2026-12 并预测 2027-01-15 15:00。"""
    horizon = 31
    xs, ys, targets = [], [], []
    for target_d in sorted(days):
        issue_d = target_d - timedelta(days=horizon)
        feat = make_long_horizon_feature(days, issue_d, target_d)
        if feat is None:
            continue
        xs.append(feat)
        ys.append([days[target_d][k] for k in TARGET_KEYS])
        targets.append(target_d)

    xs_arr = np.array(xs, dtype=np.float64)
    ys_arr = np.array(ys, dtype=np.float64)
    split_d = date(2025, 11, 1)
    tr_mask = np.array([d < split_d for d in targets])
    va_mask = ~tr_mask

    x_tr, y_tr = xs_arr[tr_mask], ys_arr[tr_mask]
    x_va, y_va = xs_arr[va_mask], ys_arr[va_mask]

    xm, xs_s = x_tr.mean(axis=0, keepdims=True), np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
    ym, ys_s = y_tr.mean(axis=0, keepdims=True), np.maximum(y_tr.std(axis=0, keepdims=True), 1e-6)

    # 在验证集评估 5 个随机种子的集成效果
    va_preds = []
    for seed in (42, 43, 44, 45, 46):
        m = WeatherMLP(x_tr.shape[1], (32, 16), 4, act="tanh", seed=seed)
        opt = Adam(m.params(), lr=0.0025, weight_decay=5e-4)
        rng = np.random.default_rng(seed)
        x_n, y_n = (x_tr - xm) / xs_s, (y_tr - ym) / ys_s
        for _ in range(120):
            perm = rng.permutation(len(x_n))
            for s in range(0, len(perm), 64):
                idx = perm[s : s + 64]
                _, cache = m.forward(x_n[idx])
                _, grads = m.backward(y_n[idx], cache)
                opt.step(grads)
        va_preds.append(m.predict((x_va - xm) / xs_s) * ys_s + ym)

    va_mean = np.mean(va_preds, axis=0)
    mae_31d = np.mean(np.abs(va_mean - y_va), axis=0)

    # 31 天持续性基线（直接用 31 天前的今天值）
    pers_31d = []
    for d in np.array(targets)[va_mask]:
        id_d = d - timedelta(days=horizon)
        pers_31d.append([days[id_d][k] for k in TARGET_KEYS])
    pers_31d = np.array(pers_31d, dtype=np.float64)
    mae_pers_31d = np.mean(np.abs(pers_31d - y_va), axis=0)

    # 回看验证集中 2026-01-15 的 31 天提前预测表现
    va_dates_arr = [d for d, keep in zip(targets, va_mask) if keep]
    idx_2026 = va_dates_arr.index(date(2026, 1, 15))
    pred_2026_31d = va_mean[idx_2026]
    obs_2026_31d = y_va[idx_2026]

    # 使用截至 2026-12-15 的全部 31 天样本重新训练 5 种子集成，预测 2027-01-15 15:00
    xm_all, xs_all = xs_arr.mean(axis=0, keepdims=True), np.maximum(xs_arr.std(axis=0, keepdims=True), 1e-6)
    ym_all, ys_all = ys_arr.mean(axis=0, keepdims=True), np.maximum(ys_arr.std(axis=0, keepdims=True), 1e-6)
    x_2027 = make_long_horizon_feature(days, date(2026, 12, 15), date(2027, 1, 15)).reshape(1, -1)

    preds_2027 = []
    for seed in (42, 43, 44, 45, 46):
        m = WeatherMLP(xs_arr.shape[1], (32, 16), 4, act="tanh", seed=seed)
        opt = Adam(m.params(), lr=0.0025, weight_decay=5e-4)
        rng = np.random.default_rng(seed)
        x_n, y_n = (xs_arr - xm_all) / xs_all, (ys_arr - ym_all) / ys_all
        for _ in range(120):
            perm = rng.permutation(len(x_n))
            for s in range(0, len(perm), 64):
                idx = perm[s : s + 64]
                _, cache = m.forward(x_n[idx])
                _, grads = m.backward(y_n[idx], cache)
                opt.step(grads)
        preds_2027.append((m.predict((x_2027 - xm_all) / xs_all) * ys_all + ym_all)[0])

    preds_2027_arr = np.array(preds_2027)
    jan15_hist = [days[d] for d in sorted(days) if d.month == 1 and d.day == 15]
    mid_jan_hist = [days[d] for d in sorted(days) if d.month == 1 and 10 <= d.day <= 20]

    return {
        "train_n": int(np.sum(tr_mask)),
        "valid_n": int(np.sum(va_mask)),
        "all_n": len(xs_arr),
        "mae_31d": mae_31d,
        "mae_pers_31d": mae_pers_31d,
        "pred_2026_31d": pred_2026_31d,
        "obs_2026_31d": obs_2026_31d,
        "pred_2027_mean": np.mean(preds_2027_arr, axis=0),
        "pred_2027_std": np.std(preds_2027_arr, axis=0),
        "jan15_hist": jan15_hist,
        "mid_jan_mean": [float(np.mean([r[k] for r in mid_jan_hist])) for k in TARGET_KEYS],
    }


def _load_font(size: int):
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_backtest_chart(mlp7: dict, rnn7: dict, out_path: Path) -> None:
    w, h = 1120, 500
    img = Image.new("RGB", (w, h), "#ffffff")
    dr = ImageDraw.Draw(img)
    f_title = _load_font(18)
    f_sm = _load_font(13)

    # 左图：训练损失与验证 MAE 收敛曲线
    lx0, ly0, lx1, ly1 = 70, 55, 500, 420
    dr.text((lx0, 18), "训练损失 (MSE) 与验证气温 MAE 收敛曲线", fill="#0f172a", font=f_title)
    dr.rectangle((lx0, ly0, lx1, ly1), outline="#cbd5e1", width=1)
    epochs = len(mlp7["train_losses"])
    max_loss = max(max(mlp7["train_losses"]), max(rnn7["train_losses"]))

    def plot_series(vals, x0, y0, x1, y1, vmax, vmin, color, width=2):
        pts = []
        for i, v in enumerate(vals):
            px = x0 + (x1 - x0) * (i / max(1, len(vals) - 1))
            py = y1 - (y1 - y0) * ((v - vmin) / max(1e-9, vmax - vmin))
            pts.append((px, py))
        dr.line(pts, fill=color, width=width)

    for g in range(5):
        gy = ly1 - (ly1 - ly0) * g / 4
        dr.line((lx0, gy, lx1, gy), fill="#f1f5f9", width=1)
        val = max_loss * g / 4
        dr.text((16, gy - 8), f"{val:.2f}", fill="#64748b", font=f_sm)
    for ep_tick in (0, 20, 40, 60, 80):
        px = lx0 + (lx1 - lx0) * ep_tick / max(1, epochs)
        dr.text((px - 8, ly1 + 8), str(ep_tick), fill="#64748b", font=f_sm)

    plot_series(mlp7["train_losses"], lx0, ly0, lx1, ly1, max_loss, 0.0, "#0284c7", 3)
    plot_series(rnn7["train_losses"], lx0, ly0, lx1, ly1, max_loss, 0.0, "#f97316", 3)
    dr.line((lx0 + 18, ly0 + 20, lx0 + 42, ly0 + 20), fill="#0284c7", width=3)
    dr.text((lx0 + 48, ly0 + 12), "MLP-7 训练MSE", fill="#0f172a", font=f_sm)
    dr.line((lx0 + 175, ly0 + 20, lx0 + 199, ly0 + 20), fill="#f97316", width=3)
    dr.text((lx0 + 205, ly0 + 12), "RNN-7 训练MSE", fill="#0f172a", font=f_sm)
    dr.text((lx0 + 18, ly0 + 36), f"最终验证气温MAE: MLP-7={mlp7['mae_model'][0]:.2f}°C, RNN-7={rnn7['mae_model'][0]:.2f}°C", fill="#334155", font=f_sm)

    # 右图：2025-11-01 ~ 2026-01-14 验证段 15:00 气温实测与预测曲线
    rx0, ry0, rx1, ry1 = 580, 55, 1085, 420
    dr.text((rx0, 18), "验证段 (2025-11 ~ 2026-01-14) 15:00 气温对比", fill="#0f172a", font=f_title)
    dr.rectangle((rx0, ry0, rx1, ry1), outline="#cbd5e1", width=1)
    obs = mlp7["valid_obs"][:, 0]
    p_mlp = mlp7["valid_pred"][:, 0]
    p_rnn = rnn7["valid_pred"][:, 0]
    vmin = math.floor(min(obs.min(), p_mlp.min(), p_rnn.min()) - 1)
    vmax = math.ceil(max(obs.max(), p_mlp.max(), p_rnn.max()) + 1)

    for g in range(5):
        gy = ry1 - (ry1 - ry0) * g / 4
        dr.line((rx0, gy, rx1, gy), fill="#f1f5f9", width=1)
        val = vmin + (vmax - vmin) * g / 4
        dr.text((532, gy - 8), f"{val:4.1f}", fill="#64748b", font=f_sm)

    plot_series(obs, rx0, ry0, rx1, ry1, vmax, vmin, "#0f172a", 3)
    plot_series(p_mlp, rx0, ry0, rx1, ry1, vmax, vmin, "#0284c7", 2)
    plot_series(p_rnn, rx0, ry0, rx1, ry1, vmax, vmin, "#f97316", 2)
    dr.line((rx0 + 14, ry0 + 20, rx0 + 36, ry0 + 20), fill="#0f172a", width=3)
    dr.text((rx0 + 42, ry0 + 12), "实测 15:00 (°C)", fill="#0f172a", font=f_sm)
    dr.line((rx0 + 170, ry0 + 20, rx0 + 192, ry0 + 20), fill="#0284c7", width=3)
    dr.text((rx0 + 198, ry0 + 12), "MLP-7", fill="#0f172a", font=f_sm)
    dr.line((rx0 + 265, ry0 + 20, rx0 + 287, ry0 + 20), fill="#f97316", width=3)
    dr.text((rx0 + 293, ry0 + 12), "RNN-7", fill="#0f172a", font=f_sm)
    dr.text((rx0, ry1 + 8), mlp7["valid_dates"][0].isoformat(), fill="#64748b", font=f_sm)
    dr.text((rx1 - 80, ry1 + 8), mlp7["valid_dates"][-1].isoformat(), fill="#64748b", font=f_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"Saved chart: {out_path}")


def draw_forecast_chart(fc: dict, out_path: Path) -> None:
    w, h = 1120, 460
    img = Image.new("RGB", (w, h), "#ffffff")
    dr = ImageDraw.Draw(img)
    f_title = _load_font(18)
    f_sm = _load_font(13)

    # 左图：2022-2026 历年 1 月 15 日 15:00 气温柱状图 + 2027 预测柱
    x0, y0, x1, y1 = 70, 55, 620, 390
    dr.text((x0, 18), "2022–2026 年 1 月 15 日 15:00 实测与 2027 神经网络预测", fill="#0f172a", font=f_title)
    dr.rectangle((x0, y0, x1, y1), outline="#cbd5e1", width=1)

    labels = [str(r["date"].year) for r in fc["jan15_hist"]] + ["2027(预测)"]
    temps = [r["t_15"] for r in fc["jan15_hist"]] + [float(fc["pred_2027_mean"][0])]
    ymin, ymax = -4.0, 24.0

    for val in (-4, 0, 5, 10, 15, 20, 24):
        py = y1 - (y1 - y0) * ((val - ymin) / (ymax - ymin))
        dr.line((x0, py, x1, py), fill="#e2e8f0" if val == 0 else "#f1f5f9", width=2 if val == 0 else 1)
        dr.text((22, py - 8), f"{val:>2}°C", fill="#64748b", font=f_sm)

    y_zero = y1 - (y1 - y0) * ((0.0 - ymin) / (ymax - ymin))
    bar_w = 50
    gap = (x1 - x0) / len(labels)
    for i, (lbl, tv) in enumerate(zip(labels, temps)):
        cx = x0 + gap * (i + 0.5)
        yt = y1 - (y1 - y0) * ((tv - ymin) / (ymax - ymin))
        top, bot = min(yt, y_zero), max(yt, y_zero)
        color = "#f97316" if i == len(labels) - 1 else ("#38bdf8" if tv < 0 else "#0284c7")
        dr.rectangle((cx - bar_w / 2, top, cx + bar_w / 2, bot), fill=color)
        dr.text((cx - 22, yt - 20 if tv >= 0 else bot + 4), f"{tv:.1f}°C", fill="#0f172a", font=f_sm)
        dr.text((cx - 26, y1 + 10), lbl, fill="#334155", font=f_sm)

    # 右侧：2027-01-15 15:00 预测摘要框
    bx0, by0, bx1, by1 = 655, 55, 1080, 412
    dr.rectangle((bx0, by0, bx1, by1), fill="#f8fafc", outline="#cbd5e1", width=1)
    dr.text((bx0 + 18, by0 + 14), "2027 年 1 月 15 日 15:00 预测结果", fill="#0f172a", font=f_title)
    p_m = fc["pred_2027_mean"]
    p_s = fc["pred_2027_std"]
    clim = fc["mid_jan_mean"]
    lines = [
        f"站号：58457 杭州萧山机场（UTC+8）",
        f"起报日：2026-12-15（提前 31 天跨月预测）",
        f"模型：5 种子集成季节残差 MLP (15→32→16→4)",
        "",
        f"预测 15:00 气温：   {p_m[0]:.2f} ± {p_s[0]:.2f} °C",
        f"预测 15:00 相对湿度：{p_m[1]:.1f} ± {p_s[1]:.1f} %",
        f"预测 15:00 站点气压：{p_m[2]:.1f} ± {p_s[2]:.1f} mmHg",
        f"预测 15:00 风速：   {p_m[3]:.2f} ± {p_s[3]:.2f} m/s",
        "",
        f"1月中旬(10–20日) 5年气候均值对照：",
        f"气温 {clim[0]:.2f} °C | 湿度 {clim[1]:.1f} % | 气压 {clim[2]:.1f} mmHg",
        f"31天验证集气温 MAE：{fc['mae_31d'][0]:.2f} °C（基线 {fc['mae_pers_31d'][0]:.2f} °C）",
    ]
    for idx, ln in enumerate(lines):
        dr.text((bx0 + 18, by0 + 50 + idx * 25), ln, fill="#1e293b", font=f_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"Saved chart: {out_path}")


def main() -> None:
    days = load_records()

    print("=== 实验一：2026-01-15 15:00 课程回测对比（验证段 2025-11-01 ~ 2026-01-14） ===")
    results = {}
    for kind, lb in [("mlp", 7), ("mlp", 14), ("rnn", 7), ("rnn", 14)]:
        res = train_short_model(kind, lb, days, epochs=80, seed=42)
        results[res["name"]] = res
        print(
            f"{res['name']:<8} | train={res['train_n']} valid={res['valid_n']} | "
            f"val_MAE(T)={res['mae_model'][0]:.3f}°C (基线 {res['mae_base'][0]:.3f}°C) | "
            f"val_MAE(U)={res['mae_model'][1]:.2f}% (基线 {res['mae_base'][1]:.2f}%) | "
            f"2026-01-15 15:00 盲测: T={res['blind_pred'][0]:.2f}°C (实测 {res['blind_obs'][0]:.2f}°C, 误={abs(res['blind_pred'][0]-res['blind_obs'][0]):.2f}), "
            f"U={res['blind_pred'][1]:.1f}% (实测 {res['blind_obs'][1]:.1f}%)"
        )

    print("\n=== 实验二：31 天跨月预测 2027-01-15 15:00 ===")
    fc = run_31day_forecast(days)
    print(f"31天样本: train={fc['train_n']}, valid={fc['valid_n']}, all={fc['all_n']}")
    print(
        f"验证集(2025-11~2026-12) 31天提前 MAE: T={fc['mae_31d'][0]:.3f}°C (31天前持续性 {fc['mae_pers_31d'][0]:.3f}°C), "
        f"U={fc['mae_31d'][1]:.2f}% (基线 {fc['mae_pers_31d'][1]:.2f}%), "
        f"Po={fc['mae_31d'][2]:.2f}mmHg, Ff={fc['mae_31d'][3]:.2f}m/s"
    )
    print(
        f"回测 2026-01-15 15:00 (31天前起报): 预测 T={fc['pred_2026_31d'][0]:.2f}°C / 实测 {fc['obs_2026_31d'][0]:.2f}°C, "
        f"U={fc['pred_2026_31d'][1]:.1f}% / 实测 {fc['obs_2026_31d'][1]:.1f}%"
    )
    pm, ps = fc["pred_2027_mean"], fc["pred_2027_std"]
    print(
        f"2027-01-15 15:00 预测 (2026-12-15起报): "
        f"T={pm[0]:.2f}±{ps[0]:.2f}°C | U={pm[1]:.1f}±{ps[1]:.1f}% | "
        f"Po={pm[2]:.2f}±{ps[2]:.2f}mmHg | Ff={pm[3]:.2f}±{ps[3]:.2f}m/s"
    )
    print("1月中旬(10-20日) 5年均值:", [round(v, 3) for v in fc["mid_jan_mean"]])

    draw_backtest_chart(results["MLP-7"], results["RNN-7"], OUT_DIR / "dl_backtest.png")
    draw_forecast_chart(fc, OUT_DIR / "dl_forecast.png")


if __name__ == "__main__":
    main()
