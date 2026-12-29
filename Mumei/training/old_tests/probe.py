"""
probe.py - test sạch nhiều adapter cùng lúc, không đụng tới memory.

Cách dùng (đặt file này cạnh chat.py):
  python probe.py <adapter_1> <adapter_2> ...
Ví dụ:
  python probe.py mumei_v3_clean_adapters/epochs/checkpoint-30 mumei_v3_clean_adapters/epochs/checkpoint-90
  python probe.py mumei_v3_clean_1_adapters/epochs/checkpoint-37 mumei_v3_clean_1_adapters_4/epochs/checkpoint-74 mumei_v3_clean_1_adapters_4/epochs/checkpoint-111
  python probe.py C:\Mumei\adapters\mumei_v3_clean_1_adapters\epochs\checkpoint-37 C:\Mumei\adapters\mumei_v3_clean_1_adapters\epochs\checkpoint-74 C:\Mumei\adapters\mumei_v3_clean_1_adapters\epochs\checkpoint-111


Mỗi câu hỏi được hỏi trong một phiên mới (không lịch sử), với:
  - mỗi adapter + "base" (tắt adapter)
  - 2 chế độ system: NONE (giống lúc train) và SYS (config.SYSTEM_PROMPT, giống chat.py khi memory trống)
  - greedy + 1 lần sampling có seed cố định
Kết quả ghi ra probe_report.md
"""
import sys, os, time, torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # Mumei\
import config
from chat import load_model

QUESTIONS = [
    # có trong data train
    "do you like printers?",
    "how do you feel about mud?",
    # không có trong data
    "hey, it's been a while! did you miss me?",
    "what's your favorite movie?",
    "my friend stopped talking to me and i don't know why",
    "i finally finished my circuits lab after 6 hours",
    "ok",
    "what's 17 times 23?",
]
SYSTEM = getattr(config, "SYSTEM_PROMPT", None) or ""
MAX_NEW = 90
SAMPLE = dict(do_sample=True, temperature=getattr(config, "TEMPERATURE", 0.7),
              top_p=getattr(config, "TOP_P", 0.9), repetition_penalty=1.1)


def main():
    paths = sys.argv[1:]
    if not paths:
        print(__doc__); return
    for p in paths:
        assert os.path.exists(os.path.join(p, "adapter_config.json")), f"không thấy adapter_config.json trong {p}"

    tok, model = load_model(paths[0])
    first = model.active_adapter if isinstance(model.active_adapter, str) else "default"
    names = [first]                                   # adapter đầu đã được load_model gắn sẵn
    for i, p in enumerate(paths[1:], 1):
        model.load_adapter(p, adapter_name=f"a{i}")
        names.append(f"a{i}")
    labels = dict(zip(names, (os.path.normpath(p) for p in paths)))
    print("adapters:", labels)

    def gen(q, use_sys, sample):
        msgs = ([{"role": "system", "content": SYSTEM}] if (use_sys and SYSTEM) else []) + \
               [{"role": "user", "content": q}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        kw = SAMPLE if sample else dict(do_sample=False)
        if sample:
            torch.manual_seed(0)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id, **kw)
        return tok.decode(out[0, ids.shape[-1]:], skip_special_tokens=True).strip().replace("\n", " ")

    lines = [f"# probe report {time.strftime('%Y-%m-%d %H:%M')}", "",
             "adapters: " + ", ".join(f"{k} = `{v}`" for k, v in labels.items()),
             f"SYSTEM_PROMPT ({len(SYSTEM)} ký tự): `{SYSTEM[:200]}`", ""]
    modes = [("NONE", False)] + ([("SYS", True)] if SYSTEM else [])
    for q in QUESTIONS:
        lines += [f"## > {q}", ""]
        for sys_name, use_sys in modes:
            for sample in (False, True):
                tag = f"{sys_name} {'sample' if sample else 'greedy'}"
                with model.disable_adapter():
                    lines.append(f"- **base** [{tag}]: {gen(q, use_sys, sample)[:200]}")
                for n in names:
                    model.set_adapter(n)
                    lines.append(f"- **{n}** [{tag}]: {gen(q, use_sys, sample)}")
                print(".", end="", flush=True)
        lines.append("")
    open("probe_report.md", "w", encoding="utf-8").write("\n".join(lines))
    print("\nđã ghi probe_report.md")


if __name__ == "__main__":
    main()
