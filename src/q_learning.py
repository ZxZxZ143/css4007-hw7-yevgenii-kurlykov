"""Online tabular Q-learning including both initialized action estimates."""

from collections import Counter, defaultdict

from .common import ACTIONS, Transition, Update


class QLearning:
    def __init__(self, alpha: float = 0.1, gamma: float = 1.0):
        self.alpha = alpha
        self.gamma = gamma
        self.values = defaultdict(float)
        self.counts = Counter()

    def update(self, transition: Transition) -> Update:
        t = transition
        old = self.values[t.state, t.action]
        successor = 0.0 if t.terminated else max(
            self.values[t.next_state, action] for action in ACTIONS)
        target = t.reward + self.gamma * successor
        new = old + self.alpha * (target - old)
        self.values[t.state, t.action] = new
        self.counts[t.state, t.action] += 1
        return Update(old, t.reward, successor, target, new)

    def greedy_actions(self, state) -> tuple[int, ...]:
        best = max(self.values[state, action] for action in ACTIONS)
        return tuple(action for action in ACTIONS if self.values[state, action] == best)
