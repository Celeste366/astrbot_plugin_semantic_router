from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass(slots=True)
class _Session:
    turn: int = 0
    next_seq: int = 0
    tools: dict[str, tuple[int, int]] = field(default_factory=dict)


class SessionStickyStore:
    def __init__(self, capacity=500):
        self.capacity = capacity
        self.sessions = OrderedDict()

    def retain(self, key, names) -> None:
        session = self.sessions.get(key)
        if session is not None:
            session.tools = {
                name: entry for name, entry in session.tools.items() if name in names
            }

    def begin(self, key, ttl, max_keep=None) -> int:
        session = self.sessions.setdefault(key, _Session())
        session.turn += 1
        session.tools = {
            name: (seq, last_turn)
            for name, (seq, last_turn) in session.tools.items()
            if session.turn - last_turn <= ttl
        }
        if max_keep is not None and (excess := len(session.tools) - max_keep) > 0:
            oldest = sorted(
                session.tools,
                key=lambda name: (session.tools[name][1], session.tools[name][0]),
            )
            for name in oldest[:excess]:
                del session.tools[name]
        self.sessions.move_to_end(key)
        if len(self.sessions) > self.capacity:
            self.sessions.popitem(last=False)
        return session.turn

    def note(self, key, turn, name) -> None:
        session = self.sessions.get(key)
        if session is None:
            return
        if name in session.tools:
            seq, last_turn = session.tools[name]
            session.tools[name] = seq, max(turn, last_turn)
        else:
            session.tools[name] = session.next_seq, turn
            session.next_seq += 1

    def note_many(self, key, turn, names: Iterable[str]) -> None:
        for name in names:
            self.note(key, turn, name)

    def ordered(self, key) -> list[str]:
        session = self.sessions.get(key)
        return (
            sorted(session.tools, key=lambda name: session.tools[name][0])
            if session
            else []
        )

    def recent(self, key):
        session = self.sessions.get(key)
        return (
            sorted(session.tools, key=lambda name: (-session.tools[name][1], name))
            if session
            else []
        )


def _recent_messages(contexts, turns):
    for index in range(len(contexts) - 1, -1, -1):
        if contexts[index].get("role") == "user":
            turns -= 1
            if not turns:
                return contexts[index:]
    return contexts


def _tool_names(messages):
    names = (
        name
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or ()
        if (name := (call.get("function") or {}).get("name"))
    )
    return list(dict.fromkeys(names))


def history_tool_names(contexts, turns):
    return _tool_names(reversed(_recent_messages(contexts, turns))) if turns else []


def chronological_history_tool_names(contexts, turns) -> list[str]:
    return _tool_names(_recent_messages(contexts, turns)) if turns else []
