"""
extract.py - reading conversations into memory. Uses the BASE model (LoRA adapter switched
off), so Mumei's persona never leaks into what gets stored.

Chunk by chunk, never only the end of the chat:
  fold()            while chatting: when the window gets too long, the oldest turns are
                    read by the extractor AND folded into the running summary, one call.
  finish_session()  when the session ends: the rest of the chat is read in chunks, then the
                    chunk summaries become one diary entry ("session" episode).

What one extraction call can write:
  moments        -> episodic (append-only)
  facts          -> semantic: "sure" ones become facts, others start as candidates
  corrections    -> semantic: replace the old wording
  events         -> episodic events (new, or the same open event updated)
  event_updates  -> close an open event with its outcome, or add a note to it
  summary        -> working memory (running summary + diary)
"""

import json

from .util import WEEKDAYS, parse_date

CHUNK_CHARS = 3500             # one extraction call reads at most this much new chat
CONTEXT_MESSAGES = 2           # already-read messages shown before a chunk, for context only
RUNNING_SUMMARY_MAX = 700      # running summary longer than this gets compressed
FAR_PAST_DAYS = 30             # extractor dates further back than this are treated as mistakes

EXTRACT_PROMPT = """today is {weekday}, {today}.
read the part of a conversation below between a user and an assistant. write down what the
assistant should remember about the USER. only use things the USER said about themselves
or their life, never things the assistant said.

known facts:
{facts}
open events:
{events}
{context}
new part of the conversation:
{conversation}

rules:
- everything you write must come from the conversation above. the <...> parts below only show
  the format, they are not real information. never invent names, pets, places or details.
- what the user says about the ASSISTANT (its name, what it is, what it likes) is not about the user.
- if the user tells their own name, add the fact "the user's name is <name>" with "sure": true.

output ONLY one json object with these keys:
"moments": things the user told or did in this part that could matter later, one short
           sentence each, starting with "they": "they <did or said something>".
           skip small talk and greetings.
"facts": lasting facts about the user: [{{"text": "the user <lasting fact>", "sure": true or false}}]
         "sure" is true only when the user said it directly about themselves.
         not moods of the day, not events.
"corrections": [{{"old": "<a known fact that is now wrong>", "new": "<the right fact>"}}]
"events": things that happen on a specific occasion (exam, interview, trip, appointment):
          [{{"title": "<short name>", "date": "YYYY-MM-DD or null", "when_text": "<the words the user used>",
             "feeling": "<how they feel about it> or null"}}]
          turn words like "friday" or "next week" into a date using today's date. if unsure, null.
"event_updates": only for the OPEN events listed above:
          [{{"title": "<open event>", "outcome": "<how it went> or null", "note": "<anything new> or null"}}]
"summary": 1-2 short sentences about this part, written by the assistant as "i" and about the
           user as "they": "they <...>, i <...>."
use [] or "" when there is nothing."""

SUMMARY_PROMPT = """join these notes about one conversation into 2-3 short sentences.
write as the assistant: "i" for the assistant, "they" for the user. start directly, no intro.
use only what is in the notes, keep names, plans and feelings the user mentioned.

notes:
{notes}

summary:"""

# words that only frame a sentence ("they mentioned that ...") and say nothing about its content
FRAME = set("""the user user's users they them their theirs i me my we us our assistant a an and or but so
to of in on at for with from about that this these those is are was were be been being am do did does
has have had not no yes it its it's also just very really some any all then than there here when what
how who which said says told tell talked talk mentioned mention asked ask discussed noted noting point
view mumei wants want feel feels felt like likes liked got get getting""".split())


def _content_words(text):
    import re
    return [w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if len(w) > 2 and w not in FRAME]


def _seen(w, convo_words):
    """w appears in the conversation: same word, or the same first 4 letters when both words are
    at least 4 long ("named" ~ "name", "fixing" ~ "fixed"). Short words must match exactly, so
    "cat" does not match "catch"."""
    if w in convo_words:
        return True
    return len(w) >= 4 and any(len(c) >= 4 and c[:4] == w[:4] for c in convo_words)


def grounded(text, convo_words, need=0.5, last_word=False, known=None):
    """True if the text is supported by the conversation. Stops copied prompt examples and
    invented details:
      - at least `need` of its content words appear in the conversation
      - last_word: the last content word must appear (for facts that is usually the name or
        thing: "... named <x>")
      - known(word): a word that is neither in the conversation nor an ordinary English word is
        an invented name -> the whole text is rejected"""
    words = _content_words(text)
    if not words:
        return False
    hits = [_seen(w, convo_words) for w in words]
    if last_word and not hits[-1]:
        return False
    if known and any(not h and not known(w) for w, h in zip(words, hits)):
        return False
    return sum(hits) / len(hits) >= need


def ground_extraction(ext, conversation_text, known=None):
    """Drops anything the extractor wrote that is not supported by the conversation."""
    cw = set(_content_words(conversation_text))
    ext = dict(ext)
    ext["facts"] = [f for f in ext["facts"] if grounded(f["text"], cw, 0.6, True, known)]
    ext["moments"] = [m for m in ext["moments"] if grounded(m, cw, known=known)]
    ext["corrections"] = [c for c in ext["corrections"] if grounded(c["new"], cw, 0.6, True, known)]
    ext["events"] = [e for e in ext["events"] if grounded(e["title"], cw, known=known)]
    ext["summary"] = ground_sentences(ext["summary"], cw, known)
    return ext


def ground_sentences(text, cw, known=None):
    import re
    keep = [s for s in re.split(r"(?<=[.!?])\s+", _strip_intro(text or ""))
            if s and grounded(s, cw, known=known)]
    return " ".join(keep)

EMPTY = {"moments": [], "facts": [], "corrections": [], "events": [], "event_updates": [], "summary": ""}


# ---------------------------------------------------------------------------
# model calls
# ---------------------------------------------------------------------------

class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def generate_base(model, tokenizer, prompt, max_new_tokens):
    import torch
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    ctx = model.disable_adapter() if hasattr(model, "disable_adapter") else _nullcontext()
    with torch.no_grad(), ctx:
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    return tokenizer.decode(out[0, ids.shape[-1]:], skip_special_tokens=True)


def _is_cue(m):
    """app.py's hidden instructions ("[the person just opened the chat ...]") are not the user."""
    c = m.get("content", "").strip()
    return m["role"] == "user" and c.startswith("[") and c.endswith("]")


def convo_text(messages):
    return "\n".join(f"{'user' if m['role'] == 'user' else 'assistant'}: {m['content']}"
                     for m in messages if m["role"] in ("user", "assistant") and not _is_cue(m))


def split_chunks(messages, limit=CHUNK_CHARS):
    """[(start, end)] index ranges, each at most `limit` characters (a single huge message
    is still its own chunk, trimmed later)."""
    out, start, size = [], 0, 0
    for i, m in enumerate(messages):
        n = len(m.get("content", "")) + 12
        if i > start and size + n > limit:
            out.append((start, i))
            start, size = i, 0
        size += n
    if start < len(messages):
        out.append((start, len(messages)))
    return out


def extract_chunk(model, tokenizer, mem, messages, context, today, max_new_tokens=500):
    ctx = ""
    if context:
        ctx = "earlier messages (already read, only for context):\n" + convo_text(context)[-800:] + "\n"
    prompt = EXTRACT_PROMPT.format(
        weekday=WEEKDAYS[today.weekday()], today=today.isoformat(),
        facts="\n".join(f"- {f['text']}" for f in mem.semantic.facts()) or "(none)",
        events="\n".join(f"- {e['title']} ({e['date'] or e.get('when_text') or 'no date'})"
                         for e in mem.events.open_list()) or "(none)",
        context=ctx, conversation=convo_text(messages)[-CHUNK_CHARS - 500:])
    ext = parse_extraction(generate_base(model, tokenizer, prompt, max_new_tokens))
    return ground_extraction(ext, convo_text((context or []) + messages), mem.emb.known_word)


def summarize_notes(model, tokenizer, notes, max_new_tokens=140):
    out = generate_base(model, tokenizer, SUMMARY_PROMPT.format(notes="\n".join(f"- {n}" for n in notes)),
                        max_new_tokens)
    return _strip_intro(" ".join(out.split()))[:600]


def _strip_intro(text):
    """The model likes to open with "from the assistant's point of view, ..." - drop that."""
    import re
    return re.sub(r"^(summary:\s*)?(from (the|my) assistant'?s? point of view,?\s*)", "", text, flags=re.I).strip()


# ---------------------------------------------------------------------------
# parsing and applying (pure Python, no model needed)
# ---------------------------------------------------------------------------

def _list(x):
    return x if isinstance(x, list) else []


def _strs(xs, lo=3, hi=300):
    return [x.strip() for x in _list(xs) if isinstance(x, str) and lo <= len(x.strip()) <= hi]


def parse_extraction(text):
    """Pulls the first JSON object out of the model output. Never raises."""
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e <= s:
        return dict(EMPTY)
    try:
        obj = json.loads(text[s:e + 1])
    except json.JSONDecodeError:
        return dict(EMPTY)
    if not isinstance(obj, dict):
        return dict(EMPTY)
    out = dict(EMPTY)
    out["moments"] = [m for m in _strs(obj.get("moments")) if "assistant" not in m.lower()]
    facts = []
    for f in _list(obj.get("facts")):
        if isinstance(f, str):                          # the model forgot the object form
            f = {"text": f, "sure": False}
        if isinstance(f, dict) and isinstance(f.get("text"), str):
            t = f["text"].strip()
            if 3 <= len(t) <= 200 and "assistant" not in t.lower():
                facts.append({"text": t, "sure": f.get("sure") is True})
    out["facts"] = facts
    out["corrections"] = [c for c in _list(obj.get("corrections"))
                          if isinstance(c, dict) and isinstance(c.get("old"), str) and isinstance(c.get("new"), str)]
    out["events"] = [ev for ev in _list(obj.get("events")) if isinstance(ev, dict) and isinstance(ev.get("title"), str)]
    out["event_updates"] = [u for u in _list(obj.get("event_updates"))
                            if isinstance(u, dict) and isinstance(u.get("title"), str)
                            and (u.get("outcome") or u.get("note"))]
    out["summary"] = obj.get("summary").strip() if isinstance(obj.get("summary"), str) else ""
    return out


def apply_extraction(mem, ext, today, source, work=None):
    """Writes one extraction result into memory. Returns a list of change lines."""
    changes = []
    session = work.id if work else None
    moment_ids = []
    for m in ext["moments"]:
        e = mem.episodes.add(m, today, "moment", session)
        if e:
            moment_ids.append(e["id"])
            changes.append(f"+ moment: {m}")
    for f in ext["facts"]:
        r = mem.semantic.add(f["text"], f["sure"], source, moment_ids, seen_in=session or source)
        if r == "new":
            changes.append(f"+ {'fact' if f['sure'] else 'candidate'}: {f['text']}")
        elif r == "promoted":
            changes.append(f"↑ fact (seen again): {f['text']}")
    for c in ext["corrections"]:
        mem.semantic.correct(c["old"], c["new"], source)
        changes.append(f"~ fact: {c['old']} -> {c['new']}")
    for ev in ext["events"]:
        d = parse_date(ev.get("date"))
        if d and (d - today).days < -FAR_PAST_DAYS:
            continue
        feeling = ev.get("feeling") if isinstance(ev.get("feeling"), str) else None
        e, new = mem.events.add(ev["title"], ev.get("date"), ev.get("when_text") or "", feeling, source)
        if e and new:
            changes.append(f"+ event: {e['title']} ({e['date'] or e['when_text'] or 'no date'})")
    for u in ext["event_updates"]:
        outcome = u.get("outcome") if isinstance(u.get("outcome"), str) else None
        note = u.get("note") if isinstance(u.get("note"), str) else None
        e = mem.events.update_by_title(u["title"], outcome, note, today, source)
        if e and outcome:
            changes.append(f"✓ event closed: {e['title']} -> {outcome}")
        elif e and note:
            changes.append(f"· event note: {e['title']}: {note}")
    if ext["summary"] and work is not None:
        work.chunk_summaries.append(ext["summary"])
    return changes


# ---------------------------------------------------------------------------
# the two entry points
# ---------------------------------------------------------------------------

def _extract_range(model, tokenizer, mem, work, end, today, source):
    """Reads history[extracted_upto:end] in chunks. Returns change lines."""
    changes = []
    start = work.extracted_upto
    part = work.history[start:end]
    for a, b in split_chunks(part):
        chunk = part[a:b]
        if any(m["role"] == "user" for m in chunk):
            ctx = work.history[max(0, start + a - CONTEXT_MESSAGES):start + a]
            ext = extract_chunk(model, tokenizer, mem, chunk, ctx, today)
            changes += apply_extraction(mem, ext, today, source, work)
        work.extracted_upto = start + b
    return changes


def fold(model, tokenizer, mem, work, n, today, source="live"):
    """Moves the oldest n messages of the window out of it: they are extracted into memory
    and folded into the running summary. Never raises (memory is best-effort)."""
    end = work.window_start + n
    before = len(work.chunk_summaries)
    changes = []
    try:
        if work.extracted_upto < end:
            changes = _extract_range(model, tokenizer, mem, work, end, today, source)
            mem.save()
        new = " ".join(work.chunk_summaries[before:])
        if new:
            work.running_summary = (work.running_summary + " " + new).strip()
        if len(work.running_summary) > RUNNING_SUMMARY_MAX:
            work.running_summary = summarize_notes(model, tokenizer, [work.running_summary])
    except Exception as e:
        print(f"[memory] reading old turns failed ({e}), they are folded without a summary")
        work.extracted_upto = max(work.extracted_upto, end)
    work.window_start = end
    return changes


def finish_session(model, tokenizer, mem, work, today, source):
    """End of a session: read whatever is not read yet, write the diary entry, save.
    Returns change lines. Raises only if the model call itself fails."""
    changes = _extract_range(model, tokenizer, mem, work, len(work.history), today, source)
    notes = work.chunk_summaries
    if notes:
        diary = notes[0] if len(notes) == 1 else summarize_notes(model, tokenizer, notes)
        # joining notes can add details that were never said: keep only supported sentences
        diary = ground_sentences(diary, set(_content_words(convo_text(work.history))), mem.emb.known_word)
        if diary and mem.episodes.add(diary, today, "session", work.id):
            changes.append(f"= diary: {diary}")
    mem.save()
    return changes
