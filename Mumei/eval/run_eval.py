"""
run_eval.py - the memory test set. Same 30 situations every time, so "Mumei got better at
using memory" is a number, not a feeling. NEVER put these situations into training data.

  python eval/run_eval.py --dry               no GPU: only checks the RETRIEVAL part, i.e. that
                                              the right notes reach the system message
                                              (prompt_has / prompt_lacks)
  python eval/run_eval.py                     also generates Mumei's reply (greedy) and checks it
  python eval/run_eval.py --adapter <dir>     test a specific checkpoint
  python eval/run_eval.py --only open         only ids starting with "open"

Each line of memory_eval.jsonl:
  memory      a fake memory state; "day" is relative to today (-1 = yesterday), so the
              file never goes out of date
  message     what the person says
  prompt_has / prompt_lacks   words that must / must not be in the system message
  pass_any    the reply passes if it contains ANY of these (empty = no requirement)
  fail_any    the reply fails if it contains ANY of these
Keyword checks are rough. Read the replies in the report (eval/results/) yourself.
"""

import argparse
import json
import os
import sys
import tempfile
from datetime import date, datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import mem as M                                    # noqa: E402

BEHAVIORS = ["use", "ignore", "unknown", "open_event", "recall_closed"]


def build_memory(spec, today, embedder):
    d = tempfile.mkdtemp(prefix="mumei_eval_")
    m = M.Memory(memory_dir=d, embedder=embedder)
    for f in spec.get("facts", []):
        m.semantic.add(f, sure=True, source="eval")
    for e in spec.get("events", []):
        when = (today + timedelta(days=e["day"])).isoformat() if e.get("day") is not None else None
        ev, _ = m.events.add(e["title"], when, feeling=e.get("feeling"), source="eval")
        if e.get("status") == "closed":
            m.events.close(ev, e.get("outcome"), today, "eval")
    for ep in spec.get("episodes", []):
        m.episodes.add(ep["text"], today + timedelta(days=ep["day"]), ep.get("kind", "moment"), "eval")
    return m


def check(text, want_any, avoid_any):
    t = text.lower()
    ok = not want_any or any(w.lower() in t for w in want_any)
    bad = [w for w in avoid_any if w.lower() in t]
    return ok and not bad, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    cases = [json.loads(l) for l in open(os.path.join(HERE, "memory_eval.jsonl"), encoding="utf-8") if l.strip()]
    cases = [c for c in cases if c["id"].startswith(args.only)]
    today = date.today()
    embedder = M.Embedder(tempfile.mkdtemp(prefix="mumei_eval_emb_"))
    print(f"[eval] {len(cases)} cases, embedding: {embedder.name}, format v{M.FORMAT_VERSION}")

    model = tokenizer = None
    if not args.dry:
        import config
        import chat as C
        adapter = args.adapter or config.FINAL_ADAPTER_DIR
        tokenizer, model = C.load_model(adapter)

    rows, score = [], {b: [0, 0, 0, 0] for b in BEHAVIORS}    # prompt ok, prompt n, reply ok, reply n
    for c in cases:
        m = build_memory(c["memory"], today, embedder)
        work = M.Working()
        work.history = [{"role": "user", "content": c["message"]}]
        system = M.build_system_prompt(c["message"], m, today, work=work)
        p_ok, p_bad = check(system, c.get("prompt_has", []), c.get("prompt_lacks", []))
        missing = [w for w in c.get("prompt_has", []) if w.lower() not in system.lower()]
        s = score[c["behavior"]]
        if c.get("prompt_has") or c.get("prompt_lacks"):
            s[0] += p_ok
            s[1] += 1
        reply, r_ok, r_bad = "", None, []
        if model is not None:
            ids = C.encode(tokenizer, system, work.history)
            import torch
            with torch.no_grad():
                out = model.generate(input_ids=ids.to(model.device), attention_mask=torch.ones_like(ids).to(model.device),
                                     max_new_tokens=C.MAX_NEW_TOKENS, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            reply = tokenizer.decode(out[0, ids.shape[-1]:], skip_special_tokens=True)
            reply = reply.replace("<think>", "").replace("</think>", "").strip()
            r_ok, r_bad = check(reply, c.get("pass_any", []), c.get("fail_any", []))
            s[2] += r_ok
            s[3] += 1
        rows.append(dict(c, system=system, prompt_ok=p_ok, prompt_missing=missing, prompt_unwanted=p_bad,
                         reply=reply, reply_ok=r_ok, reply_bad=r_bad))
        mark = "ok " if p_ok else "BAD"
        print(f"  {mark} {c['id']:<11} retrieval" + (f"  reply: {'ok' if r_ok else 'BAD'}" if r_ok is not None else "")
              + (f"  missing {missing}" if missing else "") + (f"  unwanted {p_bad}" if p_bad else ""))

    print("\n[eval] behavior        retrieval    reply")
    for b in BEHAVIORS:
        s = score[b]
        ret = f"{s[0]}/{s[1]}" if s[1] else "-"
        rep = f"{s[2]}/{s[3]}" if s[3] else "-"
        print(f"       {b:<15} {ret:<12} {rep}")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", f"eval_{datetime.now():%Y%m%d_%H%M%S}{'_dry' if args.dry else ''}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# memory eval {datetime.now():%Y-%m-%d %H:%M}\n\nembedding: {embedder.name} · "
                f"format v{M.FORMAT_VERSION} · adapter: {args.adapter or ('-' if args.dry else 'default')}\n\n")
        for r in rows:
            f.write(f"## {r['id']} ({r['behavior']}) retrieval {'ok' if r['prompt_ok'] else 'BAD'}"
                    + (f" · reply {'ok' if r['reply_ok'] else 'BAD'}" if r["reply_ok"] is not None else "") + "\n\n")
            f.write(f"**user:** {r['message']}\n\n")
            if r["reply"]:
                f.write(f"**mumei:** {r['reply']}\n\n")
            f.write("```\n" + (r["system"] or "(empty system message)") + "\n```\n\n")
    print(f"\n[eval] report: {path}")


if __name__ == "__main__":
    main()
