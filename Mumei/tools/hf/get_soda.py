"""
get_soda.py - tải 1 phần nhỏ của SODA (allenai/soda) bằng streaming, không tải cả bộ.

Chạy:  python get_soda.py
Ra file: C:\Mumei\Source\hf\soda_sample.jsonl
"""
import json, os
from datasets import load_dataset

N_KEEP = 3000          # số hội thoại muốn giữ
MIN_TURNS, MAX_TURNS = 6, 12
OUT_DIR = r"C:\Mumei\Source\hf"   # data goes to Source\, the script lives with the code

os.makedirs(OUT_DIR, exist_ok=True)
out_path = os.path.join(OUT_DIR, "soda_sample.jsonl")

ds = load_dataset("allenai/soda", split="train", streaming=True)
ds = ds.shuffle(seed=42, buffer_size=10_000)

kept = seen = 0
with open(out_path, "w", encoding="utf-8") as f:
    for row in ds:
        seen += 1
        if seen == 1:
            print("Các cột:", list(row.keys()))
        dialogue, speakers = row["dialogue"], row["speakers"]
        # chỉ giữ hội thoại 2 người, 6-12 lượt (hợp với bot nói chuyện 1-1)
        if len(set(speakers)) != 2 or not (MIN_TURNS <= len(dialogue) <= MAX_TURNS):
            continue
        f.write(json.dumps({"narrative": row["narrative"], "speakers": speakers,
                            "dialogue": dialogue}, ensure_ascii=False) + "\n")
        kept += 1
        if kept % 500 == 0:
            print(f"đã giữ {kept} / đã đọc {seen}")
        if kept >= N_KEEP:
            break

print(f"Xong: giữ {kept} hội thoại (đọc {seen} dòng) -> {out_path}")
