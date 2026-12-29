"""
episodic.py - what happened, and when.

EPISODES  memory/episodes_<id>.jsonl, append-only (one line each, never rewritten by the code
          except when you edit/delete one in the app).
    {"id", "day": "YYYY-MM-DD", "kind": "moment"|"session", "text", "session", "added"}
    "moment"  something the person told or did ("they finished their circuits lab after 6 hours")
    "session" a summary of one whole chat (the diary). The newest one is shown as
              "last time you talked" when it is recent.
    Shown ONLY when close in meaning to what the person is saying now.

EVENTS    memory/events_<id>.json, one entry per happening with a date and an outcome.
    {"id", "title", "date": "YYYY-MM-DD"|None, "when_text", "status": "open"|"closed",
     "outcome", "feeling", "notes": [{"day", "text"}], "added", "updated", "source"}
    open    coming up, or already happened and the outcome is unknown.
            ALWAYS shown, so Mumei can ask how it went.
    closed  outcome known, or more than CLOSE_AFTER_DAYS in the past without one.
            Kept forever, shown ONLY when the person brings it (or its topic) up.
    The CODE turns dates into words ("in 2 days", "was yesterday"), never the model.
"""

from .embed import cosine
from .util import (WEEKDAYS, append_jsonl, clean_line, days_phrase, next_id, now, parse_date,
                   read_json, read_jsonl, write_json, write_jsonl)

CLOSE_AFTER_DAYS = 30          # open event this far in the past with no outcome -> closed
MAX_OPEN_SHOWN = 5
MAX_RECALLED = 3               # closed events + moments brought back by topic
LAST_SESSION_DAYS = 14         # "last time you talked" only if it was this recent


class Episodes:
    def __init__(self, path, embedder):
        self.path = path
        self.emb = embedder
        self.items = read_jsonl(path)

    def add(self, text, day, kind="moment", session=None):
        text = clean_line(text, 400)
        if len(text) < 3:
            return None
        if kind == "moment" and session is not None:      # the same moment read twice in one chat
            same = [x for x in self.items if x.get("session") == session and x["kind"] == "moment"]
            if same:
                v = self.emb.vec(text)
                if max(cosine(v, sv) for sv in self.emb.vecs([x["text"] for x in same])) >= self.emb.same:
                    return None
        e = {"id": next_id(self.items), "day": day.isoformat(), "kind": kind, "text": text,
             "session": session, "added": now()}
        self.items.append(e)
        append_jsonl(self.path, e)
        return e

    def rewrite(self):
        """Only after a manual edit/delete in the app."""
        write_jsonl(self.path, self.items)

    def get(self, eid):
        return next((e for e in self.items if e["id"] == eid), None)

    def last_session(self, today):
        s = next((e for e in reversed(self.items) if e["kind"] == "session"), None)
        if not s:
            return None
        d = parse_date(s["day"])
        if not d or (today - d).days > LAST_SESSION_DAYS:
            return None
        return f"last time you talked ({days_phrase(min(0, (d - today).days))}): {s['text']}"

    def recall(self, query, today, exclude_session=None, k=MAX_RECALLED):
        """[(score, line)] for moments/past sessions close in meaning to the query."""
        pool = [e for e in self.items if e.get("session") != exclude_session or exclude_session is None]
        if not pool or not query.strip():
            return []
        q = self.emb.vec(query)
        out = []
        for e, v in zip(pool, self.emb.vecs([e["text"] for e in pool])):
            s = cosine(q, v)
            if s >= self.emb.related:
                d = parse_date(e["day"])
                when = days_phrase((d - today).days) if d else "some time ago"
                out.append((s, f"{when}: {e['text']}"))
        return sorted(out, key=lambda x: -x[0])[:k]


class Events:
    def __init__(self, path, embedder):
        self.path = path
        self.emb = embedder
        self.items = read_json(path, [])

    def save(self):
        write_json(self.path, self.items)

    def get(self, eid):
        return next((e for e in self.items if e["id"] == eid), None)

    # --- lifecycle --------------------------------------------------------------

    def tidy(self, today):
        """open -> closed when the event is long past and nobody ever said how it went."""
        changed = False
        for e in self.items:
            d = parse_date(e["date"])
            if e["status"] == "open" and d and (today - d).days > CLOSE_AFTER_DAYS:
                e.update(status="closed", updated=now())
                changed = True
        return changed

    def open_list(self, today=None):
        if today:
            self.tidy(today)
        return [e for e in self.items if e["status"] == "open"]

    def _find_open(self, title):
        pool = self.open_list()
        if not pool:
            return None
        q = self.emb.vec(title)
        best = max(zip(pool, self.emb.vecs([e["title"] for e in pool])), key=lambda x: cosine(q, x[1]))
        return best[0] if cosine(q, best[1]) >= self.emb.event_match else None

    def add(self, title, when=None, when_text="", feeling=None, source="manual"):
        """Returns (event, is_new). The same open event mentioned again is updated instead."""
        title = clean_line(title, 120)
        if not title:
            return None, False
        d = parse_date(when)
        old = self._find_open(title)
        if old:
            if d:
                old["date"] = d.isoformat()
            if feeling:
                old["feeling"] = feeling
            if when_text:
                old["when_text"] = when_text
            old.update(updated=now(), source=source)
            return old, False
        e = {"id": next_id(self.items), "title": title, "date": d.isoformat() if d else None,
             "when_text": when_text or "", "status": "open", "outcome": None, "feeling": feeling,
             "notes": [], "added": now(), "updated": now(), "source": source}
        self.items.append(e)
        return e, True

    def close(self, e, outcome, today, source="manual"):
        e.update(status="closed", outcome=clean_line(outcome, 200) or None, updated=now(), source=source)
        d = parse_date(e["date"])
        if not d or d > today:              # it ended now (early, or cancelled), not "in 2 days"
            e["date"] = today.isoformat()
        return e

    def note(self, e, text, today):
        text = clean_line(text, 200)
        if text:
            e.setdefault("notes", []).append({"day": today.isoformat(), "text": text})
            e["updated"] = now()

    def update_by_title(self, title, outcome=None, note=None, today=None, source="extract"):
        """For the extractor: closes an open event with its outcome, or adds a note to it."""
        e = self._find_open(title)
        if not e:
            return None
        if note:
            self.note(e, note, today)
        if outcome:
            self.close(e, outcome, today, source)
        return e

    def delete(self, eid):
        e = self.get(eid)
        if e:
            self.items.remove(e)
        return e

    # --- what the model sees ----------------------------------------------------

    def describe(self, e, today):
        """One line in plain words, date math already done."""
        d = parse_date(e["date"])
        if e["status"] == "closed":
            when = days_phrase((d - today).days) if d else "a while ago"
            how = f"how it went: {e['outcome']}" if e.get("outcome") else "you never found out how it went"
            line = f"{e['title']}: happened {when}. {how}"
        elif not d:
            txt = f" ({e['when_text']})" if e.get("when_text") else ""
            line = f"{e['title']}: coming up, you don't know the exact day{txt}"
        elif d >= today:
            line = f"{e['title']}: {days_phrase((d - today).days)} ({WEEKDAYS[d.weekday()]})"
        else:
            line = f"{e['title']}: was {days_phrase((d - today).days)}, you don't know how it went yet"
        if e.get("feeling") and e["status"] == "open":
            line += f". they felt {e['feeling']} about it"
        if e.get("notes"):
            line += f". latest: {e['notes'][-1]['text']}"
        return line

    def shown_open(self, today):
        def dist(e):
            d = parse_date(e["date"])
            return abs((d - today).days) if d else 15
        return [self.describe(e, today) for e in sorted(self.open_list(today), key=dist)[:MAX_OPEN_SHOWN]]

    def recall(self, query, today, k=MAX_RECALLED):
        """[(score, line)] for CLOSED events close in meaning to the query."""
        pool = [e for e in self.items if e["status"] == "closed"]
        if not pool or not query.strip():
            return []
        q = self.emb.vec(query)
        texts = [f"{e['title']}. {e.get('outcome') or ''}" for e in pool]
        out = [(cosine(q, v), self.describe(e, today)) for e, v in zip(pool, self.emb.vecs(texts))]
        return sorted([x for x in out if x[0] >= self.emb.related], key=lambda x: -x[0])[:k]
