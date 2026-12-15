"""解析 RP5 杭州萧山机场站 (58457) 原始档案，整理逐日特征与 15:00 目标序列。"""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from statistics import mean


RAW_GZ = Path(__file__).resolve().parent / "data" / "rp5_hangzhou_2022_2026.csv.gz"
CLEAN_CSV = Path(__file__).resolve().parent / "data" / "hangzhou_daily_15h.csv"


def parse_float(val: str) -> float | None:
    s = (val or "").strip().replace(",", ".")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def build_daily_dataset(src_gz: Path = RAW_GZ, out_csv: Path = CLEAN_CSV) -> list[dict]:
    raw_text = gzip.open(src_gz, "rb").read().decode("utf-8-sig")
    lines = [ln for ln in raw_text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines, delimiter=";")
    time_col = reader.fieldnames[0]

    by_day: dict[date, dict[int, dict[str, float]]] = defaultdict(dict)
    total_raw = 0
    for row in reader:
        total_raw += 1
        dt = datetime.strptime(row[time_col].strip(), "%d.%m.%Y %H:%M")
        t = parse_float(row.get("T", ""))
        u = parse_float(row.get("U", ""))
        po = parse_float(row.get("Po", ""))
        ff = parse_float(row.get("Ff", ""))
        td = parse_float(row.get("Td", ""))
        if None in (t, u, po, ff, td):
            continue
        by_day[dt.date()][dt.hour] = {
            "T": t,
            "U": u,
            "Po": po,
            "Ff": ff,
            "Td": td,
        }

    records = []
    for d in sorted(by_day):
        slots = by_day[d]
        # 要求当日至少具备 08/14/17/20（可算日均与 14:00->17:00 线性插值 15:00）
        if 14 not in slots or 17 not in slots or len(slots) < 6:
            continue
        t_15 = (2.0 * slots[14]["T"] + 1.0 * slots[17]["T"]) / 3.0
        u_15 = (2.0 * slots[14]["U"] + 1.0 * slots[17]["U"]) / 3.0
        po_15 = (2.0 * slots[14]["Po"] + 1.0 * slots[17]["Po"]) / 3.0
        ff_15 = (2.0 * slots[14]["Ff"] + 1.0 * slots[17]["Ff"]) / 3.0

        t_mean = mean(v["T"] for v in slots.values())
        u_mean = mean(v["U"] for v in slots.values())
        po_mean = mean(v["Po"] for v in slots.values())
        ff_mean = mean(v["Ff"] for v in slots.values())
        td_mean = mean(v["Td"] for v in slots.values())

        records.append(
            {
                "date": d.isoformat(),
                "obs_count": len(slots),
                "t_14": round(slots[14]["T"], 2),
                "t_17": round(slots[17]["T"], 2),
                "t_15": round(t_15, 3),
                "u_15": round(u_15, 3),
                "po_15": round(po_15, 3),
                "ff_15": round(ff_15, 3),
                "t_mean": round(t_mean, 3),
                "u_mean": round(u_mean, 3),
                "po_mean": round(po_mean, 3),
                "ff_mean": round(ff_mean, 3),
                "td_mean": round(td_mean, 3),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"原始有效记录: {total_raw} 条 | 完整整理日数: {len(records)} 天 ({records[0]['date']} ~ {records[-1]['date']})")
    return records


if __name__ == "__main__":
    recs = build_daily_dataset()
    for r in recs:
        if r["date"].endswith("-01-15"):
            print("Jan 15:", r["date"], f"T15={r['t_15']}°C, U15={r['u_15']}%, Po15={r['po_15']}mmHg, Ff15={r['ff_15']}m/s")
