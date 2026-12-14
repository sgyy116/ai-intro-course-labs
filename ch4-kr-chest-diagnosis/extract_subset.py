"""从完整 DDXPlus 数据集抽取非教程的「胸痛与急性心肺鉴别诊断」5 分类子集。"""

from __future__ import annotations

import ast
import csv
import json
import random
from pathlib import Path

RAW_DIR = Path(r"C:\Users\point\Downloads\ddxplus-raw\ddxplus-raw")
OUT_PATH = Path(__file__).resolve().parent / "data" / "chest_ddxplus.json"

DISEASES = [
    ("Possible NSTEMI / STEMI", "急性心肌梗死", "nstemi"),
    ("Unstable angina", "不稳定型心绞痛", "u_angina"),
    ("Pulmonary embolism", "肺栓塞", "pe"),
    ("Pericarditis", "心包炎", "peri"),
    ("GERD", "胃食管反流病", "gerd"),
]

# 18 项源自 release_evidences.json 的二元症状与危险因素（兼顾鉴别度与重叠混淆）
FEATURES = [
    ("E_66", "呼吸困难", "symptom"),
    ("E_220", "深吸气疼痛加重", "symptom"),
    ("E_217", "平卧加重坐起缓解", "symptom"),
    ("E_218", "劳力诱发休息缓解", "symptom"),
    ("E_14", "静息胸痛", "symptom"),
    ("E_148", "恶心/欲吐", "symptom"),
    ("E_50", "明显出汗", "symptom"),
    ("E_89", "持续乏力", "symptom"),
    ("E_155", "心悸/心律不齐", "symptom"),
    ("E_151", "身体局部水肿", "symptom"),
    ("E_45", "咯血", "symptom"),
    ("E_173", "胃至咽部烧灼感", "symptom"),
    ("E_215", "餐后症状加重", "symptom"),
    ("E_201", "咳嗽", "symptom"),
    ("E_79", "吸烟", "risk"),
    ("E_70", "超重", "risk"),
    ("E_104", "高血压史", "risk"),
    ("E_105", "冠心病/心绞痛史", "risk"),
]


def sample_split(csv_path: Path, per_disease: int, keep_diff: bool = False):
    rng = random.Random(20261214)
    buckets = {en: [] for en, _, _ in DISEASES}
    idx_map = {en: i for i, (en, _, _) in enumerate(DISEASES)}
    codes = [c for c, _, _ in FEATURES]

    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = row["PATHOLOGY"]
            if p not in buckets or len(buckets[p]) >= per_disease * 3:
                continue
            try:
                evs = set(ast.literal_eval(row["EVIDENCES"]))
            except Exception:
                continue
            mask = 0
            for bit, code in enumerate(codes):
                if code in evs:
                    mask |= 1 << bit
            try:
                age = max(0, min(110, int(round(float(row["AGE"])))))
            except Exception:
                age = 40
            sex = 1 if row["SEX"] == "M" else 0
            item = {
                "age": age,
                "sex": sex,
                "label_idx": idx_map[p],
                "mask": mask,
            }
            if keep_diff:
                try:
                    diff = ast.literal_eval(row["DIFFERENTIAL_DIAGNOSIS"])
                    item["diff"] = [[name, round(prob, 4)] for name, prob in diff[:5]]
                except Exception:
                    item["diff"] = []
                item["init_ev"] = row.get("INITIAL_EVIDENCE", "")
            buckets[p].append(item)
            if all(len(b) >= per_disease * 3 for b in buckets.values()):
                break

    selected = []
    for en, bucket in buckets.items():
        rng.shuffle(bucket)
        selected.extend(bucket[:per_disease])
    rng.shuffle(selected)
    return selected, {k: len(v) for k, v in buckets.items()}


def main() -> None:
    train_rows, train_pool = sample_split(RAW_DIR / "train.csv", 800, keep_diff=False)
    test_rows, test_pool = sample_split(RAW_DIR / "test.csv", 200, keep_diff=True)

    payload = {
        "meta": {
            "source": "DDXPlus 完整数据集 (train.csv / test.csv)",
            "subset_name": "胸痛与急性心肺鉴别诊断五分类子集（非教程呼吸道五分类）",
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "per_disease_train": 800,
            "per_disease_test": 200,
        },
        "features": [{"k": c, "n": n, "type": t} for c, n, t in FEATURES],
        "diseases": [{"en": en, "n": zh, "k": k} for en, zh, k in DISEASES],
        "train": train_rows,
        "test": test_rows,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("train:", len(train_rows), "pool:", train_pool)
    print("test:", len(test_rows), "pool:", test_pool)
    print("saved:", OUT_PATH, f"{OUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
