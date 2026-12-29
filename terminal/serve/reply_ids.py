"""STRATA_REPLY_IDS=1: a reply comes back in the history as the tokens the model wrote.

A client sends the conversation back as text.  The template trims it and the tokenizer splits it its own way, while the
model may have written the same text with other tokens; from the first one that differs the engine no longer holds the
prompt, and with a recurrent state (GDN) it goes back to the turn's checkpoint and reads the whole reply again.

A finished reply is kept with the digest of everything before its turn.  In a later prompt, a turn that follows the same
tokens and says the same text gets the reply's ids; any other turn is left as the tokenizer wrote it."""
from __future__ import annotations

import collections
import hashlib
import os
import re
import threading
from array import array

MARKUP = re.compile(r"\s*(</think>|<tool_call>|</tool_call>)\s*")   # the template trims the text on both sides of these


def enabled(cfg) -> bool:
    """The environment, else the config's "env"."""
    value = os.environ.get("STRATA_REPLY_IDS") or (cfg.get("env") or {}).get("STRATA_REPLY_IDS") or ""
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def same_text(a: str, b: str) -> bool:
    return a == b or MARKUP.sub(r"\1", a).strip() == MARKUP.sub(r"\1", b).strip()


class ReplyIds:
    def __init__(self, decode, start: int, end: int, max_tokens: int = 4_000_000):
        self.decode, self.start, self.end, self.max_tokens = decode, start, end, max_tokens
        self.replies: collections.OrderedDict[bytes, tuple[list[int], array]] = collections.OrderedDict()
        self.tokens = 0
        self.lock = threading.Lock()

    def remember(self, prompt: list[int], reply: list[int]) -> None:
        """`prompt` ends with the opening of the turn `reply` continues; `reply` has no end token."""
        if not reply or self.start in reply or self.end in reply:
            return
        at = len(prompt) - 1
        while at >= 0 and prompt[at] != self.start:
            at -= 1
        if at < 0:
            return
        key = hashlib.blake2b(array("i", prompt[:at]).tobytes(), digest_size=16).digest()
        with self.lock:
            old = self.replies.pop(key, None)
            if old is not None:
                self.tokens -= len(old[1])
            self.replies[key] = (prompt[at:], array("i", reply))
            self.tokens += len(reply)
            while self.tokens > self.max_tokens and len(self.replies) > 1:
                self.tokens -= len(self.replies.popitem(last=False)[1][1])

    def splice(self, ids: list[int]) -> tuple[list[int], int]:
        """-> (the prompt with its turns as they were written, how many turns that changed)"""
        with self.lock:
            replies = dict(self.replies)
        if not replies:
            return ids, 0
        out, changed, done, hashed, digest = [], 0, 0, 0, hashlib.blake2b(digest_size=16)
        for at in [i for i, t in enumerate(ids) if t == self.start]:
            out += ids[done:at]
            done = at
            digest.update(array("i", out[hashed:]).tobytes())
            hashed = len(out)
            key = digest.digest()
            head, reply = replies.get(key, (None, None))
            if head is None or ids[at:at + len(head)] != head:
                continue
            try:
                end = ids.index(self.end, at + len(head))
            except ValueError:
                continue
            with self.lock:                             # a conversation in use keeps its turns
                if key in self.replies:
                    self.replies.move_to_end(key)
            sent, wrote = ids[at + len(head):end], reply.tolist()
            if sent != wrote and same_text(self.decode(sent), self.decode(wrote)):
                out += head + wrote
                done = end
                changed += 1
        return (out + ids[done:], changed) if changed else (ids, 0)
