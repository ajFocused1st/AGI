"""Working memory: the last few questions and answers of one conversation.

Held in memory only (never written to disk) and used for one thing: working out what a
follow-up question refers to. Each conversation is separate; a new one starts empty.
"""

from __future__ import annotations

import threading
from collections import OrderedDict, deque

from agi_agent_runtime import Turn

MAX_TURNS = 4
MAX_CONVERSATIONS = 64


class Conversation:
    def __init__(self, max_turns: int = MAX_TURNS) -> None:
        self._turns: deque[Turn] = deque(maxlen=max_turns)
        self._lock = threading.Lock()

    @property
    def turns(self) -> tuple[Turn, ...]:
        with self._lock:
            return tuple(self._turns)

    def add(self, question: str, answer: str) -> None:
        with self._lock:
            self._turns.append(Turn(question=question, answer=answer))

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()


class ConversationBook:
    """Conversations by id (one per console tab); the least recently used is dropped first."""

    def __init__(self, max_conversations: int = MAX_CONVERSATIONS) -> None:
        self._max = max_conversations
        self._items: OrderedDict[str, Conversation] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, conversation_id: str) -> Conversation:
        with self._lock:
            conversation = self._items.get(conversation_id)
            if conversation is None:
                conversation = self._items[conversation_id] = Conversation()
            self._items.move_to_end(conversation_id)
            while len(self._items) > self._max:
                self._items.popitem(last=False)
            return conversation
