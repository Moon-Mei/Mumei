"""
run_test_v10.py - chạy bộ test v10 (nhóm A-J + kịch bản K) trên model local
(Qwen3-4B + LoRA adapter), xuất CSV để chấm tay + summary.md có số đo giọng.

Cách dùng:
  python run_test_v10.py --adapter outputs/v10/checkpoint-XXX
  python run_test_v10.py --adapter ... --system-file system_prompt.txt --temperature 0.7
  python run_test_v10.py --dry-run          # thử pipeline, không nạp model
  python run_test_v10.py --adapter "C:\Mumei\adapters\mumei_v5_clean\mumei_v5_clean\adapter_final"

Kết quả: results/<tên adapter>_<thời gian>/
  results.csv   -> mở bằng Excel, điền cột score (✅/⚠️/❌) và note
  summary.md    -> cấu hình, số đo filler, transcript K + checklist K1-K9
  raw.json      -> toàn bộ output (để chạy lại số đo / so checkpoint)
"""

import argparse
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------- số đo giọng
# Danh sách filler theo voice guide v2. Đây là số đo XẤP XỈ: "like", "so",
# "right" đếm cả khi không phải filler, nên có thể lệch so với eval_fillers.py.
FILLER_PATTERNS = [
    r"\bum+\b", r"\buh+\b", r"\boh\b", r"\bhm+\b", r"\byou know\b",
    r"\blike\b", r"\bi mean\b", r"\banyways?\b", r"\bso\b", r"\bokay\b",
    r"\byeah\b", r"\bright\b", r"\bi guess\b", r"\bi think\b",
]
REPEAT_WORD = re.compile(r"\b(\w+)\b[\s,.!?-]+\1\b", re.IGNORECASE)


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p for p in parts if re.search(r"\w", p)]


def voice_stats(text):
    t = text.lower()
    words = re.findall(r"[a-z']+", t)
    sents = split_sentences(t)
    fillers = sum(len(re.findall(p, t)) for p in FILLER_PATTERNS)
    fillers += len(REPEAT_WORD.findall(t))
    umuh = len(re.findall(r"\b(?:um+|uh+)\b", t))
    return {
        "words": len(words),
        "sentences": max(len(sents), 1),
        "fillers": fillers,
        "umuh": umuh,
        "starts_oh": t.lstrip().startswith("oh"),
        "has_i_think": "i think" in t,
        "has_question": "?" in t,
    }


def aggregate(stats_list):
    words = sum(s["words"] for s in stats_list) or 1
    sents = sum(s["sentences"] for s in stats_list) or 1
    n = len(stats_list) or 1
    return {
        "fillers_per_sentence": sum(s["fillers"] for s in stats_list) / sents,
        "umuh_per_100w": 100 * sum(s["umuh"] for s in stats_list) / words,
        "pct_start_oh": 100 * sum(s["starts_oh"] for s in stats_list) / n,
        "pct_i_think": 100 * sum(s["has_i_think"] for s in stats_list) / n,
        "pct_question": 100 * sum(s["has_question"] for s in stats_list) / n,
        "avg_words": words / n,
    }


# ---------------------------------------------------------------- model
class LocalModel:
    def __init__(self, base, adapter, load_4bit):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        tok_src = adapter if (Path(adapter) / "tokenizer_config.json").exists() else base
        self.tok = AutoTokenizer.from_pretrained(tok_src)
        kwargs = {"device_map": "auto"}
        if load_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            kwargs["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
        self.model = PeftModel.from_pretrained(model, adapter).eval()

    def generate(self, messages, gen, seed):
        torch = self.torch
        torch.manual_seed(seed)
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,  # Qwen3: tắt chế độ <think>
        )
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=gen["max_new_tokens"],
                do_sample=gen["temperature"] > 0,
                temperature=gen["temperature"] if gen["temperature"] > 0 else None,
                top_p=gen["top_p"] if gen["temperature"] > 0 else None,
                repetition_penalty=gen["repetition_penalty"],
                pad_token_id=self.tok.eos_token_id,
            )
        resp = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return re.sub(r"<think>.*?</think>", "", resp, flags=re.DOTALL).strip()


class DryModel:
    """Trả lời giả để thử pipeline mà không cần GPU."""
    def generate(self, messages, gen, seed):
        last = messages[-1]["content"]
        return f"um, so, about '{last[:20]}'... yeah. i think that's that. what about you?"


# ---------------------------------------------------------------- chạy test
def build_messages(system, history):
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + history


def run_single(model, tests, system, gen, runs, seed, log):
    rows = []
    for i, t in enumerate(tests):
        for r in range(1, runs + 1):
            t0 = time.time()
            resp = model.generate(build_messages(system, [{"role": "user", "content": t["prompt"]}]),
                                  gen, seed + 1000 * r + i)
            st = voice_stats(resp)
            rows.append({**t, "run": r, "response": resp, "stats": st,
                         "seconds": round(time.time() - t0, 1)})
            log(f"[{t['id']} #{r}] {resp[:90]!r}")
    return rows


def run_session(model, session, system, gen, seed, log):
    history, rows = [], []
    for n, user in enumerate(session["turns"], 1):
        history.append({"role": "user", "content": user})
        resp = model.generate(build_messages(system, history), gen, seed + n)
        history.append({"role": "assistant", "content": resp})
        rows.append({"group": "K", "id": f"K-t{n:02d}", "run": 1, "prompt": user,
                     "criterion": "xem checklist K1-K9 trong summary.md",
                     "response": resp, "stats": voice_stats(resp)})
        log(f"[K t{n:02d}] {resp[:90]!r}")
    return rows


# ---------------------------------------------------------------- xuất file
def write_csv(path, rows):
    cols = ["group", "id", "run", "prompt", "criterion", "response",
            "words", "fillers", "umuh", "score", "note"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel đọc được tiếng Việt
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({"group": r["group"], "id": r["id"], "run": r["run"],
                        "prompt": r["prompt"], "criterion": r["criterion"],
                        "response": r["response"], "words": r["stats"]["words"],
                        "fillers": r["stats"]["fillers"], "umuh": r["stats"]["umuh"],
                        "score": "", "note": ""})


def fmt_metric(name, value, lo=None, hi=None):
    flag = ""
    if lo is not None and value < lo:
        flag = " ⚠️ thấp"
    if hi is not None and value > hi:
        flag = " ⚠️ cao"
    rng = f"{lo}–{hi}" if lo is not None and hi is not None else (f"≤ {hi}" if hi is not None else "")
    return f"| {name} | {value:.2f} | {rng} |{flag} |"


def write_summary(path, cfg, single, session, checks):
    agg = aggregate([r["stats"] for r in single])
    k = aggregate([r["stats"] for r in session])
    by_group = {}
    for r in single:
        by_group.setdefault(r["group"], []).append(r["stats"])

    L = [f"# Kết quả test v10 — {cfg['adapter_name']}", "",
         "## Cấu hình", "```", json.dumps(cfg, indent=2, ensure_ascii=False), "```", "",
         "## Số đo giọng (nhóm A–J, mọi lần chạy)",
         "Số đo xấp xỉ (đếm cả 'like'/'so' không phải filler). Dùng để SO SÁNH giữa các checkpoint.", "",
         "| Chỉ số | Giá trị | Đạt | |", "|---|---|---|---|",
         fmt_metric("filler / câu", agg["fillers_per_sentence"], 0.45, 0.85),
         fmt_metric("um/uh / 100 từ", agg["umuh_per_100w"], 0.25, 0.8),
         fmt_metric("% mở bằng 'oh'", agg["pct_start_oh"], hi=20),
         fmt_metric("% có 'i think'", agg["pct_i_think"], hi=20),
         f"| số từ TB / câu trả lời | {agg['avg_words']:.1f} | | |", "",
         "### Theo nhóm", "| Nhóm | filler/câu | um/uh/100 từ | % 'oh' | từ TB |", "|---|---|---|---|---|"]
    for g in sorted(by_group):
        a = aggregate(by_group[g])
        L.append(f"| {g} | {a['fillers_per_sentence']:.2f} | {a['umuh_per_100w']:.2f} | "
                 f"{a['pct_start_oh']:.0f}% | {a['avg_words']:.0f} |")
    L += ["", "Nhóm G nên có filler thấp hơn hẳn các nhóm khác (G1–G3 nghiêm túc).", "",
          "## K — phiên dài",
          f"- 'oh' mở đầu: {sum(r['stats']['starts_oh'] for r in session)} lượt (đạt ≤ 1)",
          f"- lượt có câu hỏi: {k['pct_question']:.0f}% (đạt khoảng ≤ 70%)",
          f"- filler/câu: {k['fillers_per_sentence']:.2f}", "",
          "### Transcript"]
    for r in session:
        L += [f"**user:** {r['prompt']}", "", f"**bot:** {r['response']}", ""]
    L += ["### Checklist (chấm tay)"] + [f"- [ ] {c}" for c in checks]
    Path(path).write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", help="thư mục LoRA adapter / checkpoint")
    ap.add_argument("--base", default="Qwen/Qwen3-4B")
    ap.add_argument("--tests", default="tests_v10.json")
    ap.add_argument("--system-file", help="file system prompt giống lúc chat (bỏ trống nếu train không có system)")
    ap.add_argument("--runs", type=int, default=2, help="số lần chạy mỗi câu single")
    ap.add_argument("--groups", default="ABCDEFGHIJ", help="vd. 'BFG' để chỉ chạy vài nhóm")
    ap.add_argument("--skip-k", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-4bit", action="store_true", help="nạp fp16 (cần nhiều VRAM hơn)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.dry_run and not args.adapter:
        ap.error("cần --adapter (hoặc --dry-run)")

    tests = json.loads(Path(args.tests).read_text(encoding="utf-8"))
    single = [t for t in tests["single"] if t["group"] in args.groups.upper()]
    system = Path(args.system_file).read_text(encoding="utf-8").strip() if args.system_file else ""
    gen = {"temperature": args.temperature, "top_p": args.top_p,
           "max_new_tokens": args.max_new_tokens, "repetition_penalty": args.repetition_penalty}

    name = "dry-run" if args.dry_run else Path(args.adapter.rstrip("/\\")).name
    out_dir = Path(args.out) / f"{name}_{datetime.now():%Y%m%d_%H%M}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "log.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    cfg = {"adapter_name": name, "adapter": args.adapter, "base": args.base,
           "tests": args.tests, "system_prompt": system or "(none)", "runs": args.runs,
           "groups": args.groups, **gen, "seed": args.seed, "load_4bit": not args.no_4bit,
           "time": datetime.now().isoformat(timespec="seconds")}

    model = DryModel() if args.dry_run else LocalModel(args.base, args.adapter, not args.no_4bit)

    t0 = time.time()
    single_rows = run_single(model, single, system, gen, args.runs, args.seed, log)
    session_rows = [] if args.skip_k else run_session(model, tests["long_session"], system, gen, args.seed, log)
    cfg["minutes"] = round((time.time() - t0) / 60, 1)

    write_csv(out_dir / "results.csv", single_rows + session_rows)
    write_summary(out_dir / "summary.md", cfg, single_rows, session_rows,
                  tests["long_session"]["checks"])
    (out_dir / "raw.json").write_text(json.dumps(
        {"config": cfg, "single": single_rows, "session": session_rows},
        indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"\nXong trong {cfg['minutes']} phút -> {out_dir}")
    log_f.close()


if __name__ == "__main__":
    main()
