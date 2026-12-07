"""Online tabular TD(0); retain the instance between episodes and passes."""

from collections import Counter, defaultdict

from .common import Transition, Update


class TDZero:
    def __init__(self, alpha: float = 0.1, gamma: float = 1.0):
        self.alpha = alpha
        self.gamma = gamma
        self.values = defaultdict(float)
        self.counts = Counter()

    def update(self, transition: Transition) -> Update:
        t = transition
        old = self.values[t.state]
        successor = 0.0 if t.terminated else self.values[t.next_state]
        target = t.reward + self.gamma * successor
        new = old + self.alpha * (target - old)
        self.values[t.state] = new
        self.counts[t.state] += 1
        return Update(old, t.reward, successor, target, new)
