"""
get_hf_dialogs.py - tải EmpatheticDialogues (ED) + DailyDialog (DD), lọc, lấy ngẫu nhiên N hội thoại mỗi bộ.

Chạy:   python get_hf_dialogs.py            (cả 2 bộ)
        python get_hf_dialogs.py ed         (chỉ ED)
        python get_hf_dialogs.py dd         (chỉ DD)
Ra file (trong C:\Mumei\Source\hf): ed_sample.jsonl, dd_sample.jsonl
Mỗi dòng: {"source": ..., "meta": {...}, "dialogue": ["câu 1", "câu 2", ...]}

Hai bộ này nhỏ (vài chục MB) nên tải nguyên bộ rồi bốc ngẫu nhiên, ngẫu nhiên thật trên toàn bộ.
Script thử lần lượt nhiều bản trên Hugging Face, bản nào đọc được thì dùng.
"""
import json, os, random, re, sys, collections
from datasets import load_dataset, concatenate_datasets, DatasetDict

N_KEEP = 3000
SEED = 42
HERE = r"C:\Mumei\Source\hf"   # where the samples are written (the script lives with the code)

# (repo, revision) thử theo thứ tự
ED_SOURCES = [("Estwld/empathetic_dialogues_llm", None),
              ("facebook/empathetic_dialogues", "refs/convert/parquet")]
DD_SOURCES = [("agentlans/li2017dailydialog", None),
              ("li2017dailydialog/daily_dialog", "refs/convert/parquet"),
              ("ConvLab/dailydialog", None)]

# DD: chủ đề muốn giữ (nếu bản tải về có cột topic)
DD_KEEP_TOPICS = {"ordinary life", "school life", "relationship", "attitude & emotion", "work",
                  "culture & education", "health"}
DD_TOPIC_IDS = {1: "ordinary life", 2: "school life", 3: "culture & education", 4: "attitude & emotion",
                5: "relationship", 6: "tourism", 7: "health", 8: "work", 9: "politics", 10: "finance"}
# DD: cảnh mua bán / dịch vụ -> bỏ (dùng khi không có cột topic, và dùng thêm cả khi có)
SERVICE = re.compile(r"\b(sir|madam|ma'am|may i help|can i help you|how much (is|are|does)|price|menu|"
                     r"order|reservation|check[- ]?in|check[- ]?out|receipt|cash or|credit card|"
                     r"ticket|hotel|room service|discount|refund|customer|deposit|account number|"
                     r"rent|interview)\b", re.I)
ED_SKIP_SITUATION = re.compile(r"\b(suicid|kill myself|self[- ]harm|rape|abuse|molest|overdose)\w*", re.I)


def load_any(sources):
    for repo, rev in sources:
        try:
            print(f"-> thử {repo}" + (f" @ {rev}" if rev else ""))
            d = load_dataset(repo, revision=rev) if rev else load_dataset(repo)
            if isinstance(d, DatasetDict):
                d = concatenate_datasets([d[s] for s in d])
            print(f"   OK: {len(d)} dòng, cột = {d.column_names}")
            return repo, d
        except Exception as e:
            print(f"   lỗi: {type(e).__name__}: {str(e)[:150]}")
    sys.exit("Không tải được bản nào. Gửi Claude đoạn log ở trên.")


def clean(t):
    t = str(t).replace("_comma_", ",").replace(" ’ ", "'").replace(" ' ", "'")
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def turns_from(value):
    """Đổi các kiểu lưu hội thoại hay gặp thành list câu."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            parts = [p for p in re.split(r"__eou__|\n", value) if p.strip()]
            return [clean(p) for p in parts]
    out = []
    for x in value:
        if isinstance(x, dict):
            x = x.get("content") or x.get("value") or x.get("text") or x.get("utterance") or ""
        if str(x).strip():
            out.append(clean(x))
    return out


def find_col(cols, names):
    for n in names:
        if n in cols:
            return n
    return None


# ---------------------------------------------------------------- ED
def get_ed():
    repo, d = load_any(ED_SOURCES)
    cols = d.column_names
    convs = []
    if "utterance" in cols and "conv_id" in cols:          # bản gốc: mỗi dòng là 1 câu
        groups = collections.OrderedDict()
        for r in d:
            g = groups.setdefault(r["conv_id"], {"emotion": r.get("context"),
                                                 "situation": clean(r.get("prompt", "")), "rows": []})
            g["rows"].append((int(r.get("utterance_idx", 0)), clean(r["utterance"])))
        for g in groups.values():
            dl = [u for _, u in sorted(g["rows"])]
            convs.append({"meta": {"emotion": g["emotion"], "situation": g["situation"]}, "dialogue": dl})
    else:                                                   # bản đã gộp sẵn hội thoại
        dcol = find_col(cols, ["conversations", "conversation", "dialog", "dialogue", "messages", "utterances"])
        if not dcol:
            sys.exit(f"ED: không biết cột hội thoại trong {cols}. Gửi Claude dòng này.")
        ecol = find_col(cols, ["emotion", "context", "label"])
        scol = find_col(cols, ["situation", "prompt"])
        for r in d:
            convs.append({"meta": {"emotion": r.get(ecol) if ecol else None,
                                   "situation": clean(r.get(scol, "")) if scol else ""},
                          "dialogue": turns_from(r[dcol])})
    keep = [c for c in convs
            if 4 <= len(c["dialogue"]) <= 10 and not ED_SKIP_SITUATION.search(c["meta"]["situation"] or "")]
    print(f"ED: {len(convs)} hội thoại -> sau lọc (4-10 lượt, bỏ chủ đề tự hại/bạo hành) {len(keep)}")
    return repo, keep


# ---------------------------------------------------------------- DD
def get_dd():
    repo, d = load_any(DD_SOURCES)
    cols = d.column_names
    dcol = find_col(cols, ["dialog", "dialogue", "utterances", "conversation", "conversations", "messages", "text"])
    if not dcol:
        sys.exit(f"DD: không biết cột hội thoại trong {cols}. Gửi Claude dòng này.")
    tcol = find_col(cols, ["topic", "topics", "domain"])
    convs, topic_count = [], collections.Counter()
    for r in d:
        topic = r.get(tcol) if tcol else None
        if isinstance(topic, int):
            topic = DD_TOPIC_IDS.get(topic, str(topic))
        topic = str(topic).lower().strip() if topic is not None else None
        topic_count[topic] += 1
        convs.append({"meta": {"topic": topic}, "dialogue": turns_from(r[dcol])})
    if tcol:
        print("DD: phân bố topic:", dict(topic_count.most_common()))
    else:
        print("DD: bản này không có cột topic -> chỉ lọc bằng từ khoá mua bán/dịch vụ")
    keep = []
    for c in convs:
        if not (4 <= len(c["dialogue"]) <= 12):
            continue
        if tcol and c["meta"]["topic"] not in DD_KEEP_TOPICS:
            continue
        if SERVICE.search(" ".join(c["dialogue"])):
            continue
        keep.append(c)
    print(f"DD: {len(convs)} hội thoại -> sau lọc {len(keep)}")
    return repo, keep


def save(name, repo, convs):
    random.Random(SEED).shuffle(convs)
    seen, out = set(), []
    for c in convs:                                         # bỏ hội thoại trùng (DD có trùng giữa các split)
        key = " ".join(c["dialogue"])[:200]
        if key in seen:
            continue
        seen.add(key); out.append(c)
        if len(out) >= N_KEEP:
            break
    path = os.path.join(HERE, name)
    with open(path, "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps({"source": repo, **c}, ensure_ascii=False) + "\n")
    print(f"=> {len(out)} hội thoại -> {path}")
    if out:
        print("   ví dụ:", json.dumps(out[0], ensure_ascii=False)[:300])


if __name__ == "__main__":
    which = sys.argv[1:] or ["ed", "dd"]
    if "ed" in which:
        save("ed_sample.jsonl", *get_ed())
    if "dd" in which:
        save("dd_sample.jsonl", *get_dd())
