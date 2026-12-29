"""
semantic.py - lasting facts about the person ("the user has a cat named mochi").

Write rule: easy to propose, hard to become a fact.
  - the extractor marks a fact "sure" only when the person said it directly about
    themselves (name, pet, what they study). Those become facts right away.
  - anything else starts as a "candidate" and becomes a fact only after it shows up in
    EVIDENCE_TO_PROMOTE different sessions (repeating it inside one chat does not count).
  - corrections replace the old wording. Nothing is deleted automatically.
Only status == "fact" is ever shown to the model. Candidates are visible in the app.

memory/facts_<id>.json:
  [{"id", "text", "status": "fact"|"candidate", "pinned", "evidence", "seen_in": [session ids],
    "episodes": [ids], "source", "added", "updated"}]
"""

import re

from .embed import cosine
from .util import clean_line, now, next_id, read_json, write_json

EVIDENCE_TO_PROMOTE = 2
SHOW_ALL_UNDER = 12         # this few facts: show all of them; more: pinned + most relevant
TOP_K = 6


def _is_name_fact(text):
    """name facts are pinned by default. whole word only: "a cat named mochi" is not one."""
    return bool(re.search(r"\bname\b", text.lower()))


class Semantic:
    def __init__(self, path, embedder):
        self.path = path
        self.emb = embedder
        self.items = read_json(path, [])

    def save(self):
        write_json(self.path, self.items)

    def facts(self):
        return [f for f in self.items if f["status"] == "fact"]

    def get(self, fid):
        return next((f for f in self.items if f["id"] == fid), None)

    def _closest(self, text, pool=None):
        pool = self.items if pool is None else pool
        if not pool:
            return None, 0.0
        v = self.emb.vec(text)
        scored = [(f, cosine(v, fv)) for f, fv in zip(pool, self.emb.vecs([f["text"] for f in pool]))]
        return max(scored, key=lambda x: x[1])

    def add(self, text, sure=False, source="manual", episode_ids=(), pinned=None, seen_in=None):
        """Returns "new", "promoted", "seen" or None (rejected).
        seen_in: the session this came from; evidence = number of DIFFERENT sessions."""
        text = clean_line(text, 200)
        if len(text) < 3:
            return None
        seen_in = seen_in or f"{source}:{now()}"
        old, sim = self._closest(text)
        if old is not None and sim >= self.emb.same:
            seen = set(old.get("seen_in", [])) | {seen_in}
            old["seen_in"] = sorted(seen)
            old["evidence"] = len(seen)
            old["episodes"] = sorted(set(old.get("episodes", [])) | set(episode_ids))
            old["updated"] = now()
            if sure:
                old["text"] = text                     # the direct statement is the better wording
            if old["status"] == "candidate" and (sure or old["evidence"] >= EVIDENCE_TO_PROMOTE):
                old["status"] = "fact"
                return "promoted"
            return "seen"
        status = "fact" if sure or source == "manual" else "candidate"
        self.items.append({"id": next_id(self.items), "text": text, "status": status,
                           "pinned": _is_name_fact(text) if pinned is None else pinned,
                           "evidence": 1, "seen_in": [seen_in], "episodes": list(episode_ids), "source": source,
                           "added": now(), "updated": now()})
        return "new"

    def correct(self, old_text, new_text, source="correction"):
        """Replace the fact closest to old_text. Falls back to adding new_text as a fact."""
        new_text = clean_line(new_text, 200)
        f, sim = self._closest(old_text)
        if f is not None and sim >= self.emb.related:
            f.update(text=new_text, status="fact", updated=now(), source=source)
            return f
        self.add(new_text, sure=True, source=source)
        return None

    def update(self, fid, text=None, pinned=None, status=None):
        f = self.get(fid)
        if not f:
            return None
        if text is not None and text.strip():
            f["text"] = clean_line(text, 200)
        if pinned is not None:
            f["pinned"] = bool(pinned)
        if status in ("fact", "candidate"):
            f["status"] = status
        f.update(updated=now(), source="manual")
        return f

    def delete(self, fid):
        f = self.get(fid)
        if f:
            self.items.remove(f)
        return f

    def relevant(self, query):
        """What the model sees: all facts when there are few, else pinned + closest to the query."""
        facts = self.facts()
        if len(facts) <= SHOW_ALL_UNDER:
            return [f["text"] for f in facts]
        pinned = [f for f in facts if f.get("pinned")]
        if not query.strip():
            return _merge(pinned, sorted(facts, key=lambda f: f["updated"])[-TOP_K:])
        q = self.emb.vec(query)
        scored = sorted(zip(facts, self.emb.vecs([f["text"] for f in facts])),
                        key=lambda x: -cosine(q, x[1]))
        matched = [f for f, v in scored[:TOP_K] if cosine(q, v) >= self.emb.related]
        return _merge(pinned, matched)


def _merge(*groups):
    out, seen = [], set()
    for g in groups:
        for f in g:
            if f["id"] not in seen:
                seen.add(f["id"])
                out.append(f["text"])
    return out
