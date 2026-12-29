"""STRATA_REPLY_IDS: a reply comes back as the tokens the model wrote (serve/reply_ids.py).

    python -m pytest serve/test_reply_ids.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.reply_ids import ReplyIds, enabled  # noqa: E402

VOCAB = ["<|im_start|>", "<|im_end|>", "assistant", "user", "\n", "<think>", "</think>", "a", "b", "ab", " ", "c", "<tool_call>"]
ID = {t: i for i, t in enumerate(VOCAB)}


def ids(*tokens):
    return [ID[t] for t in tokens]


OPEN = ids("<|im_start|>", "assistant", "\n", "<think>")
END = ids("<|im_end|>", "\n")
ASK = ids("<|im_start|>", "user", "\n", "c", "<|im_end|>", "\n")


class ReplyIdsTest(unittest.TestCase):
    def setUp(self):
        self.r = ReplyIds(lambda x: "".join(VOCAB[i] for i in x), ID["<|im_start|>"], ID["<|im_end|>"])

    def turn(self, sent, wrote, first=ASK):
        self.r.remember(first + OPEN, wrote)
        return self.r.splice(first + OPEN + sent + END + ASK + OPEN)

    def test_other_tokens_for_the_same_text(self):
        wrote = ids("a", "b", "</think>", "ab")
        out, n = self.turn(ids("ab", "</think>", "ab"), wrote)
        self.assertEqual((out, n), (ASK + OPEN + wrote + END + ASK + OPEN, 1))

    def test_text_the_template_trimmed(self):
        wrote = ids("ab", "\n", "</think>", "\n", "\n", "c", "\n", "<tool_call>", "a")
        out, n = self.turn(ids("ab", "</think>", "c", "<tool_call>", "a"), wrote)
        self.assertEqual((out, n), (ASK + OPEN + wrote + END + ASK + OPEN, 1))

    def test_an_edited_reply_stays_as_sent(self):
        prompt = ASK + OPEN + ids("ab", "</think>", "a") + END + ASK + OPEN
        self.assertEqual(self.turn(ids("ab", "</think>", "a"), ids("a", "b", "</think>", "b")), (prompt, 0))

    def test_a_reply_to_another_prompt_stays_as_sent(self):
        self.r.remember(ASK + ASK + OPEN, ids("a", "b", "</think>", "ab"))
        prompt = ASK + OPEN + ids("ab", "</think>", "ab") + END + ASK + OPEN
        self.assertEqual(self.r.splice(prompt), (prompt, 0))

    def test_every_turn_of_a_conversation(self):
        """The second reply was written after the first one as written: its turn is found only once that one is back."""
        one, two = ids("a", "b", "</think>", "ab"), ids("c", " ", "</think>", "a", "b")
        self.r.remember(ASK + OPEN, one)
        held = ASK + OPEN + one + END + ASK + OPEN
        self.r.remember(held, two)
        sent = ASK + OPEN + ids("ab", "</think>", "ab") + END + ASK + OPEN + ids("c", "</think>", "ab") + END + ASK + OPEN
        self.assertEqual(self.r.splice(sent), (held + two + END + ASK + OPEN, 2))

    def test_the_memory_is_bounded(self):
        self.r.max_tokens = 5
        for n in range(1, 5):
            self.r.remember(ASK * n + OPEN, ids("a", "b", "c"))
        self.assertEqual((len(self.r.replies), self.r.tokens), (1, 3))

    def test_off_by_default(self):
        self.assertFalse(enabled({}))
        self.assertTrue(enabled({"env": {"STRATA_REPLY_IDS": "1"}}))


if __name__ == "__main__":
    unittest.main()
