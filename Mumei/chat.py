"""
python chat.py
python chat.py --adapter output/checkpoints/checkpoint-120   # test a specific epoch

Multi-turn chat with the fine-tuned adapter + external memory (the mem/ package).

  working   : the chat history of this session; when it gets too long, older turns are
              read into memory AND folded into a running summary, never silently cut.
  semantic  : lasting facts about you                  -> memory/facts_<id>.json
  episodic  : moments + one diary entry per session    -> memory/episodes_<id>.jsonl
              events with a date and an outcome        -> memory/events_<id>.json

Every turn the system message is rebuilt from memory (mem.build_system_prompt).
It is NOT stored in `history`, so saved session files stay clean.
When a session ends, it is saved to sessions/<timestamp>.json and the base model
(adapter off) reads whatever part of it was not read yet.

Commands (numbers are the ids shown by /memory):
  /exit, /quit                 end the session, save it, update memory
  /reset                       same, then start a new session
  /memory                      show everything
  /remember <fact>             add a fact
  /forget <id>                 delete fact <id>
  /pin <id>                    pin/unpin fact <id> (pinned facts are always shown)
  /event <title> [@YYYY-MM-DD] add an event, e.g. /event circuits exam @2026-10-03
  /done <id> <how it went>     close event <id> with its outcome
  /drop <id>                   close event <id> without an outcome
  /debug                       toggle printing the system message sent each turn
"""

import argparse
import json
import os
import re
from datetime import date, datetime

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import config
import mem as M

SESSIONS_DIR = getattr(config, "SESSIONS_DIR", "sessions")
MAX_NEW_TOKENS = getattr(config, "MAX_NEW_TOKENS", 256)
TEMPERATURE = getattr(config, "TEMPERATURE", 0.8)
TOP_P = getattr(config, "TOP_P", 0.9)
# 1.0 = off. Values like 1.1 punish repeated tokens and flatten Mumei's repetitions ("i, i know").
REPETITION_PENALTY = getattr(config, "REPETITION_PENALTY", 1.0)
TEMPLATE_KWARGS = {"enable_thinking": False}             # must match train.py
SUMMARIZE_CHUNK = 6                                      # messages folded into the summary at a time


def load_model(adapter_dir):
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb = None
    if config.USE_4BIT:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    # Per-epoch checkpoints have no tokenizer files; the base tokenizer is identical.
    try:
        tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    except (OSError, ValueError):
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    base = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME, quantization_config=bnb, torch_dtype=dtype, device_map={"": 0})
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return tokenizer, model


def encode(tokenizer, system_text, turns):
    msgs = ([{"role": "system", "content": system_text}] if system_text else []) + turns
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **TEMPLATE_KWARGS)
    # Same tokenization as train.py: render to text, then tokenize without extra special tokens.
    return tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]


Session = M.Working     # one chat: history, visible window, running summary (mem/working.py)


def build_input(tokenizer, model, mem, sess, user_msg, debug=False):
    """System message from memory + the visible window. If it doesn't fit, the oldest turns
    of the window are read into memory and folded into the running summary, then retry."""
    budget = config.MAX_SEQ_LENGTH - MAX_NEW_TOKENS
    while True:
        system_text = M.build_system_prompt(user_msg, mem, work=sess)
        window = sess.history[sess.window_start:]
        ids = encode(tokenizer, system_text, window)
        # always keep at least the newest user+assistant pair and the current message
        if ids.shape[-1] <= budget or len(window) <= SUMMARIZE_CHUNK + 1:
            break
        changes = M.fold(model, tokenizer, mem, sess, SUMMARIZE_CHUNK, date.today())
        if debug:
            print(f"[working] folded {SUMMARIZE_CHUNK} messages" + "".join(f"\n  {c}" for c in changes))
    if ids.shape[-1] > budget:                       # still too long (very long messages):
        ids = encode(tokenizer, system_text, window[-1:])   # system + current message only
        if ids.shape[-1] > budget:
            ids = ids[:, -budget:]
    if debug:
        print(f"--- system ---\n{system_text or '(empty)'}\n--------------")
    return ids


@torch.no_grad()
def reply(tokenizer, model, input_ids):
    input_ids = input_ids.to(model.device)
    out = model.generate(
        input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
        max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
        repetition_penalty=REPETITION_PENALTY,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    text = tokenizer.decode(out[0, input_ids.shape[-1]:], skip_special_tokens=True)
    return text.replace("<think>", "").replace("</think>", "").strip()


def save_session(sess, adapter_dir):
    if not any(m["role"] == "user" for m in sess.history):
        return None
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    path = os.path.join(SESSIONS_DIR, f"session_{sess.started_at:%Y%m%d_%H%M%S}.json")
    n = 1
    while os.path.exists(path):          # two sessions started in the same second: don't overwrite
        n += 1
        path = os.path.join(SESSIONS_DIR, f"session_{sess.started_at:%Y%m%d_%H%M%S}_{n}.json")
    data = {"started_at": sess.started_at.isoformat(timespec="seconds"),
            "ended_at": datetime.now().isoformat(timespec="seconds"),
            "adapter": adapter_dir, "messages": sess.history}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def end_session(sess, adapter_dir, tokenizer, model, mem):
    """Save the session, then let the extractor read the part of it not read yet."""
    path = save_session(sess, adapter_dir)
    if not path:
        return
    print(f"[saved {path}]")
    try:
        changes = M.finish_session(model, tokenizer, mem, sess, date.today(), os.path.basename(path))
        print("[memory] " + ("\n  ".join([""] + changes) if changes else "nothing new"))
    except Exception as e:     # memory is best-effort, never lose the session because of it
        mem.save()
        print(f"[memory] extraction failed: {e}\n  retry with: python -m mem extract {path}")


def show_memory(mem, sess=None):
    today = date.today()
    print("FACTS:")
    for f in mem.semantic.items:
        tag = "[pin] " if f.get("pinned") else ""
        extra = "" if f["status"] == "fact" else f"  (candidate, seen {f['evidence']}x, not shown yet)"
        print(f"  {f['id']}. {tag}{f['text']}{extra}")
    print("EVENTS:")
    mem.events.tidy(today)
    for e in mem.events.items:
        print(f"  {e['id']}. [{e['status']}] {mem.events.describe(e, today)}")
    print("LAST SESSION:\n  " + (mem.episodes.last_session(today) or "(none)"))
    if sess and sess.running_summary:
        print("THIS SESSION (folded part):\n  " + sess.running_summary)
    print()


def handle_command(cmd, mem, sess=None):
    """Returns True if `cmd` was a memory command."""
    def num(s):
        return int(s) if s.strip().isdigit() else -1

    if cmd == "/memory":
        show_memory(mem, sess)
    elif cmd.startswith("/remember "):
        mem.semantic.add(cmd[10:], sure=True, source="manual")
        mem.save()
        print("[memory] saved\n")
    elif cmd.startswith("/forget "):
        gone = mem.semantic.delete(num(cmd[8:]))
        mem.save()
        print(f"[memory] forgot: {gone['text']}\n" if gone else "[memory] no such id\n")
    elif cmd.startswith("/pin "):
        f = mem.semantic.get(num(cmd[5:]))
        if f:
            mem.semantic.update(f["id"], pinned=not f.get("pinned"))
            mem.save()
        print(f"[memory] {'pinned' if f['pinned'] else 'unpinned'}: {f['text']}\n" if f else "[memory] no such id\n")
    elif cmd.startswith("/event "):
        m = re.match(r"/event (.+?)(?:\s+@(\d{4}-\d{2}-\d{2}))?$", cmd)
        if not m:
            print("[memory] usage: /event <title> [@YYYY-MM-DD]\n")
            return True
        mem.events.add(m.group(1), m.group(2), source="manual")
        mem.save()
        print("[memory] event saved\n")
    elif cmd.startswith("/done ") or cmd.startswith("/drop "):
        parts = cmd[6:].split(" ", 1)
        e = mem.events.get(num(parts[0]))
        if e:
            outcome = parts[1] if cmd.startswith("/done ") and len(parts) > 1 else None
            mem.events.close(e, outcome, date.today())
            mem.save()
        print(f"[memory] closed: {e['title']}\n" if e else "[memory] no such event\n")
    else:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=config.FINAL_ADAPTER_DIR)
    args = ap.parse_args()

    print(f"Loading {config.MODEL_NAME} + adapter {args.adapter} ...")
    tokenizer, model = load_model(args.adapter)
    mem = M.Memory()
    print(f"[memory] {mem.counts()}")
    sess, debug = Session(), False
    print("Ready. /exit to quit, /memory to see what i remember.\n")

    try:
        while True:
            user = input("you: ").strip()
            if not user:
                continue
            if user in ("/exit", "/quit"):
                break
            if user == "/reset":
                end_session(sess, args.adapter, tokenizer, model, mem)
                sess = Session()
                print("[new session]\n")
                continue
            if user == "/debug":
                debug = not debug
                print(f"[debug {'on' if debug else 'off'}]\n")
                continue
            if user.startswith("/") and handle_command(user, mem, sess):
                continue

            sess.history.append({"role": "user", "content": user})
            ids = build_input(tokenizer, model, mem, sess, user, debug)
            answer = reply(tokenizer, model, ids)
            sess.history.append({"role": "assistant", "content": answer})
            print(f"mumei: {answer}\n")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        end_session(sess, args.adapter, tokenizer, model, mem)


if __name__ == "__main__":
    main()
