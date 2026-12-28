import json
import os
import threading
from datetime import datetime, timezone

def today():
    """Today's date in UTC, like '2026-12-27'."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")

class DailyLimit:
    """Counts uses per day: one total for the whole app, and one count per visitor."""

    def __init__(self, total, per_visitor, path):
        self.total, self.per_visitor, self.path = total, per_visitor, path
        self.lock = threading.Lock()
        self.day, self.used, self.visitors = today(), 0, {}
        if os.path.exists(path):        # remember today's total after a restart
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
            if saved["day"] == self.day:
                self.used = saved["used"]

    def take(self, visitor):
        """Use one go. Returns None if allowed, or a message saying why not."""
        with self.lock:                 # one visitor at a time, so two can't take the last go
            if self.day != today():     # a new day: start again from zero
                self.day, self.used, self.visitors = today(), 0, {}
            if self.used >= self.total:
                return "FinRAG has reached its limit for today. Please come back tomorrow."
            if self.visitors.get(visitor, 0) >= self.per_visitor:
                return "You have reached your limit for today. Please come back tomorrow."
            self.used += 1
            self.visitors[visitor] = self.visitors.get(visitor, 0) + 1
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"day": self.day, "used": self.used}, f)
            return None
