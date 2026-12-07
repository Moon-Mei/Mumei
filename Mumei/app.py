"""
app.py - Mumei as a local web app (chat in the browser instead of the terminal).

  pip install fastapi uvicorn
  python app.py                                         # then open http://127.0.0.1:8000
  python app.py --adapter output/checkpoints/checkpoint-120
  python app.py --host 0.0.0.0                          # open from your phone on the same wifi.
                                                        # there is NO password: home wifi only.

Folder layout (same folder as before, plus static/):
  app.py  chat.py  mem/  config.py  static/index.html

What it adds on top of chat.py (chat.py still works on its own, nothing in it changed):
  - streaming replies (text appears while Mumei "types"), stop button
  - Mumei talks first when you open the app (asks about yesterday's exam, etc.)
  - Mumei sometimes says something on her own when you go quiet (NUDGE_* below)
  - history tab: read old sessions from sessions/
  - memory tab: view / edit / pin / delete facts, events and episodes (moments + diary)
  - a session ends when you press "Phiên mới", after SESSION_IDLE_MIN minutes of silence,
    or when you stop the server (Ctrl+C once, then wait for the memory to be saved)

One model instance, one person: every generation (reply, summary, extraction) takes the
same GPU lock, so requests queue instead of running at the same time.
"""

import argparse
import json
import os
import random
import re
import threading
import time
from contextlib import asynccontextmanager
from datetime import date
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

import config
import chat as C
import mem as M

HERE = os.path.dirname(os.path.abspath(__file__))
SESSION_IDLE_MIN = getattr(config, "SESSION_IDLE_MIN", 30)   # silence -> session saved + memory updated
NUDGE_MIN_SEC = getattr(config, "NUDGE_MIN_SEC", 180)        # quiet this long before Mumei may speak...
NUDGE_MAX_SEC = getattr(config, "NUDGE_MAX_SEC", 480)        # ...picked at random in this range
NUDGE_CHANCE = getattr(config, "NUDGE_CHANCE", 0.5)          # and only this often ("sometimes")

# Hidden user turns that tell Mumei to speak first. They are sent to the model but never
# shown or saved. v0.3 was NOT trained on them, so openers may be a bit off. If you later
# write training data for openers, use these EXACT strings as the user turn.
GREET_CUE = "[the person just opened the chat and hasn't said anything yet. you talk first.{hint}]"
NUDGE_CUE = ("[the person has been quiet for a few minutes. say one short thing on your own: "
             "a small thought, or something about what you were talking about. "
             "don't ask if they're still there.]")

THINK_TAG = re.compile(r"</?think>")


def ndjson(obj):
    return json.dumps(obj, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------------------
# state (one model, one user, one live session)
# ---------------------------------------------------------------------------

class State:
    def __init__(self, adapter):
        self.adapter = adapter
        self.tokenizer, self.model = C.load_model(adapter)
        self.mem = M.Memory()
        self.sess = C.Session()
        self.seq = 1                        # session number, lets the page notice a new session
        self.gpu = threading.Lock()         # one generation at a time
        self.mem_lock = threading.RLock()   # memory objects / files
        self.stop = threading.Event()       # set by /api/stop
        self.last_activity = time.time()
        self.last_end = None                # result of the last end_session, shown on the page


S: Optional[State] = None


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------

class _StopFlag(StoppingCriteria):
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


def _clean(raw, final=False):
    s = THINK_TAG.sub("", raw).lstrip()
    if not final:                                   # hold back a half-streamed "<thi"
        i = s.rfind("<")
        if i != -1 and ("<think>".startswith(s[i:]) or "</think>".startswith(s[i:])):
            s = s[:i]
    return s


def stream_generate(input_ids, result):
    """Yields text pieces as they are generated. Caller must hold S.gpu.
    The full cleaned reply ends up in result["text"]."""
    tok, model = S.tokenizer, S.model
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=300)
    S.stop.clear()
    input_ids = input_ids.to(model.device)
    kwargs = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                  max_new_tokens=C.MAX_NEW_TOKENS, do_sample=True, temperature=C.TEMPERATURE,
                  top_p=C.TOP_P, repetition_penalty=C.REPETITION_PENALTY,
                  pad_token_id=tok.pad_token_id or tok.eos_token_id, streamer=streamer,
                  stopping_criteria=StoppingCriteriaList([_StopFlag(S.stop)]))
    error = []

    def run():
        try:
            with torch.no_grad():
                model.generate(**kwargs)
        except Exception as e:          # never leave the streamer waiting forever
            error.append(e)
            streamer.end()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    raw, sent = "", ""
    try:
        for piece in streamer:
            raw += piece
            clean = _clean(raw)
            if clean.startswith(sent) and len(clean) > len(sent):
                yield clean[len(sent):]
                sent = clean
    finally:
        S.stop.set()                    # also stops generation if the browser went away
        worker.join()
        result["text"] = _clean(raw, final=True).strip()
        if error:
            result["error"] = str(error[0])


def _drop_cue(sess):
    """Remove the hidden cue again. If folding happened meanwhile, keep the pointers in range."""
    sess.history.pop()
    sess.window_start = min(sess.window_start, len(sess.history))
    sess.extracted_upto = min(sess.extracted_upto, len(sess.history))


def run_turn(user_text=None, cue=None, kind=None, relevance="", check=None):
    """One assistant message, streamed as NDJSON lines:
       {"t": "..."} pieces, then {"done": true} (or {"done": true, "skipped": true}).
    user_text: a real message from the person.  cue: hidden instruction (greet / nudge).
    check: called inside the lock; return False to skip (the situation changed while waiting)."""
    with S.gpu:
        if check and not check():
            yield ndjson({"done": True, "skipped": True})
            return
        sess = S.sess
        seq = S.seq
        if user_text is not None:
            sess.history.append({"role": "user", "content": user_text})
            relevance = user_text
            S.last_activity = time.time()
        else:
            sess.history.append({"role": "user", "content": cue})       # hidden, removed below
        try:
            with S.mem_lock:
                ids = C.build_input(S.tokenizer, S.model, S.mem, sess, relevance)
        except Exception as e:
            if user_text is None:
                _drop_cue(sess)
            yield ndjson({"error": f"could not build the input: {e}"})
            yield ndjson({"done": True})
            return
        if user_text is None:
            _drop_cue(sess)

        result = {}
        try:
            for piece in stream_generate(ids, result):
                yield ndjson({"t": piece})
        finally:
            text = result.get("text", "")
            if text and S.seq == seq:
                msg = {"role": "assistant", "content": text}
                if kind:
                    msg["kind"] = kind              # "greet" / "nudge": Mumei spoke first
                sess.history.append(msg)
            S.last_activity = time.time()
        if result.get("error"):
            yield ndjson({"error": result["error"]})
        yield ndjson({"done": True, "text": result.get("text", "")})


def greet_hint(today):
    """Something worth opening with, computed by code (the model never does date math)."""
    best = None
    for e in S.mem.events.open_list(today):
        d = M.parse_date(e["date"])
        if not d:
            continue
        delta = (d - today).days
        if -3 <= delta <= -1:
            rank, line = 0, f"the {e['title']} was {M.days_phrase(delta)}, ask how it went."
        elif delta == 0:
            rank, line = 1, f"they have the {e['title']} today."
        elif delta == 1:
            rank, line = 2, f"they have the {e['title']} tomorrow."
        else:
            continue
        if best is None or rank < best[0]:
            best = (rank, line)
    return " " + best[1] if best else ""


# ---------------------------------------------------------------------------
# ending a session
# ---------------------------------------------------------------------------

def end_current(reason):
    """Save the live session, extract memory from it, start a fresh one."""
    with S.gpu:
        old = S.sess
        S.sess = C.Session()
        S.seq += 1
        path = C.save_session(old, S.adapter)           # None if the person never spoke
        if not path:
            S.last_end = None
            return None
        print(f"[saved {path}] ({reason}) reading the rest into memory...")
        try:
            with S.mem_lock:
                changes = M.finish_session(S.model, S.tokenizer, S.mem, old, date.today(),
                                           os.path.basename(path))
        except Exception as e:       # memory is best-effort, the session file is already saved
            with S.mem_lock:
                S.mem.save()
            changes = [f"(extraction failed: {e}; retry with: python -m mem extract {path})"]
        print("[memory] " + ("\n  ".join([""] + changes) if changes else "nothing new"))
        S.last_end = {"file": os.path.basename(path), "reason": reason, "changes": changes,
                      "seq": S.seq}
        return S.last_end


def idle_watcher():
    while True:
        time.sleep(30)
        try:
            spoke = any(m["role"] == "user" for m in S.sess.history)
            if spoke and time.time() - S.last_activity > SESSION_IDLE_MIN * 60 and not S.gpu.locked():
                end_current("idle")
        except Exception as e:
            print(f"[idle watcher] {e}")


# ---------------------------------------------------------------------------
# web API
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=idle_watcher, daemon=True).start()
    yield
    print("[shutting down] saving the session, don't press Ctrl+C again...")
    end_current("shutdown")


app = FastAPI(lifespan=lifespan)


class ChatIn(BaseModel):
    message: str


class FactIn(BaseModel):
    fact: Optional[str] = None
    pinned: Optional[bool] = None
    status: Optional[str] = None          # "fact" / "candidate"


class EventIn(BaseModel):
    title: Optional[str] = None
    date: Optional[str] = None
    when_text: Optional[str] = None
    status: Optional[str] = None
    outcome: Optional[str] = None
    feeling: Optional[str] = None


class EpisodeIn(BaseModel):
    text: str


def stream(gen):
    return StreamingResponse(gen, media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/config")
def api_config():
    return {"nudge_min_sec": NUDGE_MIN_SEC, "nudge_max_sec": NUDGE_MAX_SEC,
            "session_idle_min": SESSION_IDLE_MIN, "adapter": S.adapter, "model": config.MODEL_NAME}


@app.get("/api/state")
def api_state():
    return {"seq": S.seq, "busy": S.gpu.locked(), "last_end": S.last_end}


@app.get("/api/session")
def api_session():
    return {"seq": S.seq, "started_at": S.sess.started_at.isoformat(timespec="seconds"),
            "messages": S.sess.history}


@app.post("/api/chat")
def api_chat(body: ChatIn):
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "empty message")
    return stream(run_turn(user_text=text))


@app.post("/api/greet")
def api_greet():
    """Called when the page opens on an empty session."""
    today = date.today()
    with S.mem_lock:
        hint = greet_hint(today)
    return stream(run_turn(cue=GREET_CUE.format(hint=hint), kind="greet", relevance=hint,
                           check=lambda: not S.sess.history))


@app.post("/api/nudge")
def api_nudge():
    """Called by the page after a random quiet time. The server decides whether to speak."""
    def eligible():
        h = S.sess.history
        if not h:
            return False
        since_user = []
        for m in reversed(h):
            if m["role"] == "user":
                break
            since_user.append(m)
        if any(m.get("kind") == "nudge" for m in since_user):   # at most one per silence
            return False
        return time.time() - S.last_activity >= NUDGE_MIN_SEC * 0.9

    if S.gpu.locked() or not eligible() or random.random() >= NUDGE_CHANCE:
        return stream(iter([ndjson({"done": True, "skipped": True})]))
    last_user = next((m["content"] for m in reversed(S.sess.history) if m["role"] == "user"), "")
    return stream(run_turn(cue=NUDGE_CUE, kind="nudge", relevance=last_user, check=eligible))


@app.post("/api/stop")
def api_stop():
    S.stop.set()
    return {"ok": True}


@app.post("/api/end")
def api_end():
    res = end_current("manual")
    return {"seq": S.seq, "result": res}


# --- history ---------------------------------------------------------------

SESSION_FILE = re.compile(r"^session_\d{8}_\d{6}(_\d+)?\.json$")


@app.get("/api/sessions")
def api_sessions():
    d = C.SESSIONS_DIR
    if not os.path.isdir(d):
        return []
    out = []
    for name in sorted(os.listdir(d), reverse=True):
        if not SESSION_FILE.match(name):
            continue
        data = M.read_json(os.path.join(d, name), None)
        if not data:
            continue
        msgs = data.get("messages", [])
        first = next((m["content"] for m in msgs if m["role"] == "user"), "")
        out.append({"name": name, "started_at": data.get("started_at"), "ended_at": data.get("ended_at"),
                    "count": len(msgs), "preview": first[:80], "adapter": data.get("adapter")})
    return out


@app.get("/api/sessions/{name}")
def api_session_file(name: str):
    if not SESSION_FILE.match(name):
        raise HTTPException(400, "bad name")
    data = M.read_json(os.path.join(C.SESSIONS_DIR, name), None)
    if data is None:
        raise HTTPException(404, "not found")
    return data


# --- memory ----------------------------------------------------------------

def _memory_view():
    today = date.today()
    mem = S.mem
    if mem.events.tidy(today):
        mem.save()
    return {
        "facts": sorted(mem.semantic.items, key=lambda f: (f["status"] != "fact", not f.get("pinned"), f["id"])),
        "events": [dict(e, describe=mem.events.describe(e, today))
                   for e in sorted(mem.events.items, key=lambda e: (e["status"] == "closed", e["date"] or "9999"))],
        "episodes": list(reversed(mem.episodes.items)),
        "running_summary": S.sess.running_summary,
        "embedding": mem.emb.name,
        "system_preview": M.build_system_prompt("", mem, today) or "(empty: no system message)",
    }


@app.get("/api/memory")
def api_memory():
    with S.mem_lock:
        return _memory_view()


@app.post("/api/memory/facts")
def add_fact(body: FactIn):
    if not body.fact or not body.fact.strip():
        raise HTTPException(400, "empty fact")
    with S.mem_lock:
        S.mem.semantic.add(body.fact, sure=True, source="manual", pinned=body.pinned)
        S.mem.save()
        return _memory_view()


@app.patch("/api/memory/facts/{fid}")
def edit_fact(fid: int, body: FactIn):
    with S.mem_lock:
        if not S.mem.semantic.update(fid, body.fact, body.pinned, body.status):
            raise HTTPException(404, "no such fact")
        S.mem.save()
        return _memory_view()


@app.delete("/api/memory/facts/{fid}")
def delete_fact(fid: int):
    with S.mem_lock:
        if S.mem.semantic.delete(fid) is None:
            raise HTTPException(404, "no such fact")
        S.mem.save()
        return _memory_view()


def _find_event(eid):
    e = S.mem.events.get(eid)
    if not e:
        raise HTTPException(404, "no such event")
    return e


@app.post("/api/memory/events")
def add_event(body: EventIn):
    if not body.title or not body.title.strip():
        raise HTTPException(400, "empty title")
    with S.mem_lock:
        S.mem.events.add(body.title, body.date or None, body.when_text or "", body.feeling or None, "manual")
        S.mem.save()
        return _memory_view()


@app.patch("/api/memory/events/{eid}")
def edit_event(eid: int, body: EventIn):
    with S.mem_lock:
        e = _find_event(eid)
        if body.title is not None and body.title.strip():
            e["title"] = body.title.strip()
        if body.date is not None:
            d = M.parse_date(body.date)
            e["date"] = d.isoformat() if d else None
        if body.when_text is not None:
            e["when_text"] = body.when_text.strip()
        if body.feeling is not None:
            e["feeling"] = body.feeling.strip() or None
        if body.outcome is not None:
            e["outcome"] = body.outcome.strip() or None
        if body.status is not None:
            if body.status not in ("open", "closed"):
                raise HTTPException(400, "status must be open / closed")
            e["status"] = body.status
        e.update(updated=M.now(), source="manual")
        S.mem.save()
        return _memory_view()


@app.delete("/api/memory/events/{eid}")
def delete_event(eid: int):
    with S.mem_lock:
        e = _find_event(eid)
        S.mem.events.items.remove(e)
        S.mem.save()
        return _memory_view()


@app.patch("/api/memory/episodes/{eid}")
def edit_episode(eid: int, body: EpisodeIn):
    with S.mem_lock:
        e = S.mem.episodes.get(eid)
        if not e:
            raise HTTPException(404, "no such episode")
        e["text"] = " ".join(body.text.split())[:400]
        S.mem.episodes.rewrite()
        return _memory_view()


@app.delete("/api/memory/episodes/{eid}")
def delete_episode(eid: int):
    with S.mem_lock:
        e = S.mem.episodes.get(eid)
        if not e:
            raise HTTPException(404, "no such episode")
        S.mem.episodes.items.remove(e)
        S.mem.episodes.rewrite()
        return _memory_view()


# ---------------------------------------------------------------------------

def main():
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=config.FINAL_ADAPTER_DIR)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    # memory/ and sessions/ are relative paths: always use the folder app.py is in,
    # no matter which folder the terminal was in when you started it.
    os.chdir(HERE)

    # check the port BEFORE spending 1-2 minutes loading the model
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((args.host, args.port))
        except OSError:
            print(f"[!] port {args.port} is already in use (another app.py still running?).\n"
                  f"    close it, or start with: python app.py --port {args.port + 1}")
            return
    if args.host != "127.0.0.1":
        print("[!] listening on the network with NO password. only do this on your own wifi.")

    print(f"Loading {config.MODEL_NAME} + adapter {args.adapter} ...")
    S = State(args.adapter)
    print(f"[memory] {S.mem.counts()}")
    print(f"Open http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
