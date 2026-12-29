"""
prompt.py - THE ONLY place that decides what the memory part of the system message looks
like. chat.py, app.py and the training-data generator must all call build_system_prompt(),
so what Mumei was trained on and what she gets at runtime can never drift apart.

FORMAT_VERSION 2. If you change anything below (block names, order, wording of the rules),
bump the version and regenerate the memory training data before the next training run.

    <SYSTEM_PROMPT from config.py, if any>

    <MEMORY_RULES>

    today is friday, 2026-10-31.

    about this person:
    - <fact>                                   semantic: pinned + relevant facts
    things going on in their life:
    - <open event, date already in words>      episodic: ALWAYS shown while open
    you remember this from before:
    - <closed event / past moment>             episodic: only when related to the message
    last time you talked (2 days ago): ...     episodic: newest diary entry, if recent
    earlier in this conversation: ...          working: summary of folded-away turns

Empty blocks are left out. With no memory at all, only the base prompt is sent.
"""

from datetime import date

from .util import WEEKDAYS

FORMAT_VERSION = 2
MEMORY_CHAR_BUDGET = 1400      # ~350 tokens: MAX_SEQ_LENGTH is only 1024 for prompt + reply

MEMORY_RULES = (
    "use the notes below only when they matter for what the person just said. "
    "don't list them back. if the person asks about something that is not in your notes, "
    "say honestly that you don't remember, don't make it up."
)


def build_system_prompt(message, mem, today=None, work=None, base_prompt=None):
    """Returns the system message text ("" if there is no base prompt and no memory)."""
    today = today or date.today()
    base = mem.base_prompt if base_prompt is None else base_prompt
    session_id = work.id if work else None

    facts = mem.semantic.relevant(message)
    open_events = mem.events.shown_open(today)
    recalled = sorted(mem.events.recall(message, today) +
                      mem.episodes.recall(message, today, exclude_session=session_id),
                      key=lambda x: -x[0])
    recalled = [line for _, line in recalled[:3]]
    last = mem.episodes.last_session(today)
    earlier = work.running_summary if work else ""

    # over budget: drop the least important lines first (recalled, then facts that are not first)
    def size():
        return sum(len(x) + 3 for x in facts + open_events + recalled) + len(last or "") + len(earlier)
    while size() > MEMORY_CHAR_BUDGET and recalled:
        recalled.pop()
    while size() > MEMORY_CHAR_BUDGET and len(facts) > 3:
        facts.pop()

    blocks = []
    if facts:
        blocks.append("about this person:\n" + "\n".join(f"- {f}" for f in facts))
    if open_events:
        blocks.append("things going on in their life:\n" + "\n".join(f"- {e}" for e in open_events))
    if recalled:
        blocks.append("you remember this from before:\n" + "\n".join(f"- {r}" for r in recalled))
    if last:
        blocks.append(last)
    if earlier:
        blocks.append(f"earlier in this conversation: {earlier}")

    parts = [base] if base else []
    if blocks:
        parts.append(MEMORY_RULES)
        parts.append(f"today is {WEEKDAYS[today.weekday()]}, {today.isoformat()}.")
        parts += blocks
    return "\n\n".join(parts)
