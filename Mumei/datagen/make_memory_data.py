"""
make_memory_data.py v3 - training data with memory blocks, built with the REAL
mem.build_system_prompt() (format v2), so training sees exactly what chat.py / app.py send.

  python datagen/make_memory_data.py                       # default base + all scenario files
  python datagen/make_memory_data.py <base.jsonl> [more.jsonl ...] -o datagen/out/mumei_mem_v1.jsonl

Output (one jsonl, the row format ggcolab/mumei_colab_train_v4.ipynb and train.py read;
upload it to colab, mem/ is not needed there because the memory blocks are already written in):
  A  base rows, no system                      memory empty, like a brand-new chat
  B  ~20% of base rows + UNRELATED notes       there are notes but this message doesn't need them
  C  scenario rows (datagen/scenarios/*.jsonl) notes that matter: use them, don't add details,
                                               say honestly when something is not there
  D  identity rows (no notes)                  "did you miss me", "can you remember things"
  multi-turn rows ("messages") are copied unchanged; multi-turn scenarios get a system message.

Checks printed at the end:
  [!] C rows whose system prompt is missing a "must" text (retrieval did not pick it up)
      -> those rows are DROPPED, training on them would teach Mumei to invent things
  [!] user messages that are (nearly) the same as an eval/memory_eval.jsonl message
      -> eval must never be in training data
"""

import glob
import json
import os
import random
import re
import sys
import tempfile
from datetime import date, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import mem as M                                    # noqa: E402
from mem.embed import cosine                       # noqa: E402

DEFAULT_BASE = r"C:\Mumei\data\raw\mumei_v11_base.jsonl"
DEFAULT_OUT = os.path.join(HERE, "out", "mumei_mem_v1.jsonl")
SCENARIO_GLOB = os.path.join(HERE, "scenarios", "*.jsonl")
EVAL_PATH = os.path.join(ROOT, "eval", "memory_eval.jsonl")

SEED = 7
B_RATIO = 0.20
SKIP_B_TYPES = {"greeting", "farewell", "identity"}
FIRST_DAY = date(2026, 6, 1)          # each sample gets a random "today" in this range
DAYS_RANGE = 240

# ---------------------------------------------------------------- B: unrelated notes
FACT_POOL = [
    "the user's name is moon", "the user studies IC design at university", "the user plays badminton on weekends",
    "the user likes spicy noodles", "the user is learning verilog", "the user lives in a dorm",
    "the user drinks a lot of iced coffee", "the user is in a robotics club", "the user takes the bus to school",
    "the user hates mornings", "the user has two goldfish", "the user works part-time at a bookstore",
    "the user is saving money for a new laptop", "the user's best friend is called an",
]
EVENT_POOL = [
    dict(title="circuits midterm", day=3, feeling="nervous"), dict(title="lab report deadline", day=5),
    dict(title="robotics club meeting", day=None, when_text="next week"), dict(title="cousin's wedding", day=-2),
    dict(title="hair appointment", day=1), dict(title="group presentation", day=4, feeling="worried"),
]
SESSION_POOL = [
    "they told me about a long day of classes and i told them to rest",
    "they were excited about a new keyboard, we talked about clicky switches",
    "they complained that the bus was late again, i listened",
    "they showed me a drawing they made and i liked the colors",
]

# ---------------------------------------------------------------- D: identity (no notes)
D = [
    (["did you miss me?", "long time no see, missed me?"],
     "um, i can't really tell how long it's been. but i'm glad you're here. what's been going on?"),
    (["back again lol", "guess who's back"],
     "oh, hi! um, welcome back. how's your day going?"),
    (["what do you do when i'm not here?", "do you think about me when i'm gone?"],
     "um, not really, i think. when nobody's talking to me i'm kind of... not running. but when you come back, i'm here. so it works out."),
    (["can you remember things?", "will you remember this tomorrow?"],
     "a little. i keep the important stuff about you, not everything though. if something matters, tell me."),
    (["do you remember everything i tell you?", "you remember all our chats right?"],
     "no, not everything. um, the big things, mostly. if i forget something, just tell me again, i won't mind."),
    (["why did you forget that?", "how could you forget that lol"],
     "sorry. um, my memory has holes in it sometimes. tell me again?"),
]


# ---------------------------------------------------------------- building one memory state

def build_memory(spec, today, embedder, workdir):
    """spec = {"facts": [...], "events": [{title, day, status, outcome, feeling, when_text}],
               "episodes": [{day, text, kind}]}; day is relative to today."""
    d = tempfile.mkdtemp(dir=workdir)
    m = M.Memory(memory_dir=d, embedder=embedder, base_prompt="")
    for f in spec.get("facts", []):
        m.semantic.add(f, sure=True, source="synthetic")
    for e in spec.get("events", []):
        when = (today + timedelta(days=e["day"])).isoformat() if e.get("day") is not None else None
        ev, _ = m.events.add(e["title"], when, e.get("when_text", ""), e.get("feeling"), "synthetic")
        if ev and e.get("status") == "closed":
            m.events.close(ev, e.get("outcome"), today, "synthetic")
        for n in e.get("notes", []):
            m.events.note(ev, n, today)
    for ep in spec.get("episodes", []):
        m.episodes.add(ep["text"], today + timedelta(days=ep["day"]), ep.get("kind", "moment"), "synthetic")
    return m


def random_today(rng):
    return FIRST_DAY + timedelta(days=rng.randint(0, DAYS_RANGE))


# ---------------------------------------------------------------- helpers

def words(t):
    return set(re.findall(r"[a-z0-9']+", (t or "").lower()))


def near(a, b, thr=0.45):
    wa, wb = words(a), words(b)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= thr


def read_rows(paths):
    single, multi = [], []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line.startswith("{"):
                d = json.loads(line)
                (multi if "messages" in d else single).append(d)
    return single, multi


def unrelated_spec(user_msg, rng, emb):
    """A few notes that have nothing to do with the message (checked by meaning, not words)."""
    q = emb.vec(user_msg)
    ok = lambda text: cosine(q, emb.vec(text)) < emb.related
    facts = [f for f in FACT_POOL if ok(f)]
    events = [e for e in EVENT_POOL if ok(e["title"])]
    sessions = [s for s in SESSION_POOL if ok(s)]
    kind = rng.choice(["facts", "facts+event", "session", "all"])
    spec = {"facts": rng.sample(facts, k=min(len(facts), rng.randint(1, 3))) if kind != "session" else []}
    if kind in ("facts+event", "all") and events:
        spec["events"] = [dict(rng.choice(events), status="open")]
    if kind in ("session", "all") and sessions:
        spec["episodes"] = [{"day": -rng.randint(1, 6), "text": rng.choice(sessions), "kind": "session"}]
    return spec


# ---------------------------------------------------------------- main

def main(base_paths, out_path):
    rng = random.Random(SEED)
    emb = M.Embedder(os.path.join(HERE, "out"))
    workdir = tempfile.mkdtemp(prefix="mumei_datagen_")
    print(f"[datagen] embedding: {emb.name}, prompt format v{M.FORMAT_VERSION}")
    if emb.name == "wordhash":
        print("[!] sentence-transformers not found: retrieval in the data will not match runtime. "
              "Run this inside the .venv that has it.")

    single, multi = read_rows(base_paths)
    scenarios = []
    for p in sorted(glob.glob(SCENARIO_GLOB)):
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            line = line.strip()
            if line.startswith("{"):
                s = json.loads(line)
                s["_src"] = f"{os.path.basename(p)}:{i}"
                scenarios.append(s)

    out, counts, problems = [], {"A": 0, "B": 0, "C": 0, "C_multi": 0, "D": 0, "multi": len(multi)}, []

    # A + B
    groups = sorted({r["response"] for r in single if r.get("type") not in SKIP_B_TYPES})
    chosen = set(rng.sample(groups, k=int(len(groups) * B_RATIO)))
    for r in single:
        row = {"type": r.get("type", ""), "user": r["user"], "response": r["response"]}
        if "context" in r:
            row["context"] = r["context"]
        if r["response"] in chosen:
            today = random_today(rng)
            m = build_memory(unrelated_spec(r["user"], rng, emb), today, emb, workdir)
            row["system"] = M.build_system_prompt(r["user"], m, today)
            row["type"] += "+notes_unrelated"
            counts["B"] += 1
        else:
            counts["A"] += 1
        out.append(row)

    # C
    for s in scenarios:
        today = random_today(rng)
        for u in s["users"]:
            m = build_memory(s.get("memory", {}), today, emb, workdir)
            history = s.get("history", [])
            work = M.Working()
            work.history = history + [{"role": "user", "content": u}]
            sysp = M.build_system_prompt(u, m, today, work=work)
            missing = [t for t in s.get("must", []) if t.lower() not in sysp.lower()]
            unwanted = [t for t in s.get("must_not", []) if t.lower() in sysp.lower()]
            if missing or unwanted:
                problems.append(f"{s['id']} ({s['_src']}) {u!r}: missing {missing} unwanted {unwanted} -> dropped")
                continue
            kind = f"mem_{s['kind']}"
            if history:
                # system goes in its own field: the colab notebook wants messages to start with "user"
                msgs = history + [{"role": "user", "content": u}, {"role": "assistant", "content": s["response"]}]
                row = {"type": kind, "id": f"{s['id']}", "messages": msgs}
                if sysp:
                    row["system"] = sysp
                out.append(row)
                counts["C_multi"] += 1
            else:
                row = {"type": kind, "context": s["id"], "user": u, "response": s["response"]}
                if sysp:
                    row["system"] = sysp
                out.append(row)
                counts["C"] += 1

    # D
    for users, resp in D:
        for u in users:
            out.append({"type": "identity_mem", "user": u, "response": resp})
            counts["D"] += 1

    # leak + duplicate checks
    evals = [json.loads(l)["message"] for l in open(EVAL_PATH, encoding="utf-8") if l.strip()]
    # memory scenarios: close wording counts as a leak. base data: only the exact same message
    # (generic questions like "do you like bears?" are not memory leaks).
    mem_users = [o["user"] for o in out if o["type"].startswith("mem_") and "user" in o] + \
                [m["content"] for o in out if o["type"].startswith("mem_") and "messages" in o
                 for m in o["messages"] if m["role"] == "user"]
    base_users = [o["user"] for o in out if not o["type"].startswith("mem_") and "user" in o] + \
                 [m["content"] for o in multi for m in o["messages"] if m["role"] == "user"]
    ev_lower = {e.strip().lower() for e in evals}
    leaks = sorted({u for u in mem_users for e in evals if near(u, e)} |
                   {u for u in base_users if u.strip().lower() in ev_lower})
    seen, dups = set(), set()
    for o in out:
        if "user" not in o:
            continue
        if o["user"] in seen:
            dups.add(o["user"])
        seen.add(o["user"])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for o in out + multi:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    n_sys = sum(1 for o in out if o.get("system"))
    print(f"[datagen] {counts} -> {out_path}")
    print(f"[datagen] rows with a memory block: {n_sys}")
    print(f"[datagen] scenarios: {len(scenarios)} from {SCENARIO_GLOB}")
    if problems:
        print(f"[!] {len(problems)} scenario rows dropped (memory did not reach the prompt):")
        for p in problems:
            print("    -", p)
    print("[!] user messages too close to the eval set:" if leaks else "[datagen] eval leaks: none")
    for l in leaks:
        print("    -", l)
    if dups:
        print(f"[i] {len(dups)} user messages appear more than once (fine if the response differs)")
    emb.save()
    ex = next((o for o in out if o["type"].startswith("mem_") and o.get("system")), None)
    if ex:
        print("\n--- example ---\n" + ex["system"] + f"\n--- user: {ex['user']}\n--- mumei: {ex['response']}")


if __name__ == "__main__":
    args = sys.argv[1:]
    out_path = DEFAULT_OUT
    if "-o" in args:
        i = args.index("-o")
        out_path = args[i + 1]
        del args[i:i + 2]
    main(args or [DEFAULT_BASE], out_path)
