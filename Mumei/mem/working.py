"""
working.py - working memory: the chat that is happening right now. Lives in RAM only.

  history          every message of this session (saved to sessions/ when it ends)
  window_start     history[:window_start] is no longer sent to the model, it is covered
                   by running_summary instead (so nothing is silently cut off)
  extracted_upto   history[:extracted_upto] has already been read by the extractor.
                   Extraction happens chunk by chunk WHILE chatting (every time old turns
                   are folded away) and once more for the rest when the session ends,
                   so long sessions are read from start to end, not just the last part.
  chunk_summaries  the extractor's summary of each chunk, joined into the diary entry
"""

from datetime import datetime


class Working:
    def __init__(self):
        self.history = []
        self.window_start = 0
        self.extracted_upto = 0
        self.running_summary = ""
        self.chunk_summaries = []
        self.started_at = datetime.now()
        self.id = f"{self.started_at:%Y%m%d_%H%M%S}"

    def unextracted(self):
        return self.history[self.extracted_upto:]
