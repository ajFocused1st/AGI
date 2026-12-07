from __future__ import annotations

import unittest

from agi_memory import Conversation, ConversationBook


class ConversationTests(unittest.TestCase):
    def test_keeps_only_the_latest_turns(self) -> None:
        conversation = Conversation(max_turns=2)
        for index in range(3):
            conversation.add(f"question {index}", f"answer {index}")
        self.assertEqual([turn.question for turn in conversation.turns], ["question 1", "question 2"])
        conversation.clear()
        self.assertEqual(conversation.turns, ())

    def test_each_id_has_its_own_conversation_and_old_ones_are_dropped(self) -> None:
        book = ConversationBook(max_conversations=2)
        book.get("a").add("q", "a")
        self.assertEqual(book.get("b").turns, ())
        self.assertEqual(len(book.get("a").turns), 1)
        book.get("b").add("q", "a")
        book.get("a")
        book.get("c")  # "b" was the least recently used, so it is dropped
        self.assertEqual(len(book.get("a").turns), 1)
        self.assertEqual(book.get("b").turns, ())


if __name__ == "__main__":
    unittest.main()
