"""读取从 DDXPlus 抽取的胸痛五分类子集，解码特征 x 与标签 label。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "chest_ddxplus.json"


def age_group(age: int) -> str:
    if age < 18:
        return "未成年"
    if age < 40:
        return "18–39"
    if age < 65:
        return "40–64"
    return "65+"


def load_dataset(
    path: Path = DEFAULT_DATA,
) -> Tuple[List[dict], List[dict], Dict[str, str], Dict[str, str], Dict[str, str]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    features = {item["k"]: item["n"] for item in raw["features"]}
    feature_types = {item["k"]: item["type"] for item in raw["features"]}
    labels = {item["k"]: item["n"] for item in raw["diseases"]}
    label_keys = list(labels)

    def decode(split: str) -> List[dict]:
        rows = []
        for idx, item in enumerate(raw[split]):
            mask = item["mask"]
            x = {code: (mask >> bit) & 1 for bit, code in enumerate(features)}
            x["age"] = age_group(item["age"])
            x["sex"] = "男" if item["sex"] else "女"
            rec = {
                "id": f"{split}-{idx}",
                "age_raw": item["age"],
                "x": x,
                "label": label_keys[item["label_idx"]],
            }
            if "diff" in item:
                rec["diff"] = item["diff"]
            if "init_ev" in item:
                rec["init_ev"] = item["init_ev"]
            rows.append(rec)
        return rows

    return decode("train"), decode("test"), features, labels, feature_types
