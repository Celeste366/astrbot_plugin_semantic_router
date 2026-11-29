from collections import OrderedDict


class SessionStickyStore:
    def __init__(self, capacity=500):
        self.capacity = capacity
        self.sessions = OrderedDict()

    def begin(self, key, ttl):
        turn, tools = self.sessions.get(key, (0, {}))
        turn += 1
        self.sessions[key] = (
            turn,
            {name: n for name, n in tools.items() if turn - n <= ttl},
        )
        self.sessions.move_to_end(key)
        if len(self.sessions) > self.capacity:
            self.sessions.popitem(last=False)
        return turn

    def note(self, key, turn, name):
        if key in self.sessions:
            _, tools = self.sessions[key]
            tools[name] = max(turn, tools.get(name, 0))

    def recent(self, key):
        _, tools = self.sessions.get(key, (0, {}))
        return sorted(tools, key=lambda name: (-tools[name], name))


def history_tool_names(contexts, turns):
    if not turns:
        return []
    names = []
    remaining = turns
    for message in reversed(contexts):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or ():
                function = call.get("function") or {}
                if name := function.get("name"):
                    names.append(name)
        if message.get("role") == "user":
            remaining -= 1
            if not remaining:
                break
    return list(dict.fromkeys(names))
