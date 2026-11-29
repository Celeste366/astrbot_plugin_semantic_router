import asyncio
from time import monotonic


class ProviderUnavailable(RuntimeError):
    pass


class CircuitBreaker:
    def __init__(self, threshold=3, cooldown=60, clock=monotonic):
        self.threshold = threshold
        self.cooldown = cooldown
        self.clock = clock
        self.failures = 0
        self.open_until = 0.0
        self.probing = False
        self.generation = 0

    @property
    def available(self):
        return self.clock() >= self.open_until and not self.probing

    async def run(self, operation, timeout_ms):
        if not self.available:
            raise ProviderUnavailable("circuit open")
        generation = self.generation
        probe = bool(self.open_until)
        if probe:
            self.probing = True
        try:
            result = await asyncio.wait_for(operation(), timeout_ms / 1000)
        except Exception:
            if generation == self.generation:
                self.failures += 1
                if self.failures >= self.threshold:
                    self.open_until = self.clock() + self.cooldown
                    self.generation += 1
            raise
        else:
            if generation == self.generation:
                self.failures = 0
                self.open_until = 0
            return result
        finally:
            if probe:
                self.probing = False
