"""
mem - Mumei's external memory (v2, rebuilt from scratch; the old memory.py is in deleted/).

  SEMANTIC   lasting facts about the person            memory/facts_<id>.json      semantic.py
  EPISODIC   what happened and when                    memory/episodes_<id>.jsonl  episodic.py
             events with an open/closed lifecycle      memory/events_<id>.json
  WORKING    the chat happening right now (RAM only)                               working.py
  (procedural memory, HOW Mumei reacts, lives in the LoRA weights, not here)

Reading: every turn, prompt.build_system_prompt() picks what fits the current message
(by meaning, embed.py) and turns it into plain text. Nothing here changes model weights.
Writing: extract.py reads the chat chunk by chunk with the base model.

Everything is plain JSON / JSONL you can open and edit (or edit in the app's memory tab).

CLI (no GPU needed except `extract`):
  python -m mem show
  python -m mem prompt "hi, i'm back"           print the system message that would be sent
  python -m mem extract sessions/x.json         re-read a saved session into memory
"""

import os

from .embed import Embedder
from .episodic import Episodes, Events
from .extract import apply_extraction, finish_session, fold, parse_extraction
from .prompt import FORMAT_VERSION, build_system_prompt
from .semantic import Semantic
from .util import days_phrase, now, parse_date, read_json
from .working import Working

try:
    import config
except ImportError:
    config = None

MEMORY_DIR = getattr(config, "MEMORY_DIR", "memory")
USER_ID = getattr(config, "USER_ID", "default")


class Memory:
    """All stores together. chat.py and app.py only talk to this class."""

    def __init__(self, user_id=USER_ID, memory_dir=MEMORY_DIR, embedder=None, base_prompt=None):
        os.makedirs(memory_dir, exist_ok=True)
        self.dir = memory_dir
        self.emb = embedder or Embedder(memory_dir)
        self.semantic = Semantic(os.path.join(memory_dir, f"facts_{user_id}.json"), self.emb)
        self.episodes = Episodes(os.path.join(memory_dir, f"episodes_{user_id}.jsonl"), self.emb)
        self.events = Events(os.path.join(memory_dir, f"events_{user_id}.json"), self.emb)
        self.base_prompt = (getattr(config, "SYSTEM_PROMPT", None) or "") if base_prompt is None else base_prompt

    def save(self):
        """Episodes are appended as they come; facts, events and the vector cache are saved here."""
        self.semantic.save()
        self.events.save()
        self.emb.save()

    def counts(self):
        return (f"{len(self.semantic.facts())} facts (+{len(self.semantic.items) - len(self.semantic.facts())} "
                f"candidates), {len(self.events.open_list())} open events, "
                f"{len(self.episodes.items)} episodes, embedding: {self.emb.name}")


__all__ = ["Memory", "Working", "build_system_prompt", "fold", "finish_session", "apply_extraction",
           "parse_extraction", "FORMAT_VERSION", "days_phrase", "parse_date", "read_json", "now"]
