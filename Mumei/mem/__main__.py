"""python -m mem show | prompt "<message>" | extract sessions/<file>.json"""

import os
import sys
from datetime import date

from . import Memory, Working, build_system_prompt, finish_session, read_json


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("show", "prompt", "extract"):
        print(__doc__)
        return
    mem, today, cmd = Memory(), date.today(), sys.argv[1]
    if cmd == "show":
        print(mem.counts())
        print("\nFACTS")
        for f in mem.semantic.items:
            tag = "[pin] " if f.get("pinned") else ""
            print(f"  {f['id']}. {tag}{f['text']}" + ("" if f["status"] == "fact" else f"  (candidate x{f['evidence']})"))
        print("\nEVENTS")
        mem.events.tidy(today)
        for e in mem.events.items:
            print(f"  {e['id']}. [{e['status']}] {mem.events.describe(e, today)}")
        print("\nEPISODES (last 10)")
        for e in mem.episodes.items[-10:]:
            print(f"  {e['id']}. {e['day']} {e['kind']}: {e['text']}")
    elif cmd == "prompt":
        print(build_system_prompt(" ".join(sys.argv[2:]), mem, today) or "(empty: no system message)")
    elif cmd == "extract":
        import config
        from chat import load_model
        session = read_json(sys.argv[2], None)
        tokenizer, model = load_model(getattr(config, "FINAL_ADAPTER_DIR", None))
        work = Working()
        work.history = session["messages"]
        work.id = os.path.basename(sys.argv[2]).removeprefix("session_").removesuffix(".json")
        for line in finish_session(model, tokenizer, mem, work, today, os.path.basename(sys.argv[2])):
            print(line)
    mem.emb.save()


if __name__ == "__main__":
    main()
