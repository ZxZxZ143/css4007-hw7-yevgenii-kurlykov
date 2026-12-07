"""Incremental every-visit Monte Carlo evaluation of complete episodes."""

from collections import Counter, defaultdict
from collections.abc import Sequence

from .common import Transition


class MonteCarlo:
    def __init__(self, gamma: float = 1.0):
        self.gamma = gamma
        self.counts = Counter()
        self.return_sums = defaultdict(float)
        self.values = {}

    def observe_episode(self, episode: Sequence[Transition]) -> list[float]:
        if not episode or not episode[-1].terminated:
            raise ValueError("Monte Carlo requires a complete episode")
        if any(t.terminated for t in episode[:-1]):
            raise ValueError("An episode cannot continue after termination")
        returns = [0.0] * len(episode)
        total = 0.0
        for index in range(len(episode) - 1, -1, -1):
            total = episode[index].reward + self.gamma * total
            returns[index] = total
        for transition, value in zip(episode, returns):
            state = transition.state
            self.counts[state] += 1
            self.return_sums[state] += value
            self.values[state] = self.return_sums[state] / self.counts[state]
        return returns
