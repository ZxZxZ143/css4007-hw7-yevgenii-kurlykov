"""Empirical transition model and synchronous fixed-policy evaluation."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from .common import END, State, Transition


class ModelBased:
    def __init__(self):
        self.pair_counts = Counter()
        self.transition_counts = Counter()
        self.reward_sums = defaultdict(float)

    def observe(self, transition: Transition) -> None:
        t = transition
        self.pair_counts[t.state, t.action] += 1
        key = (t.state, t.action, t.next_state)
        self.transition_counts[key] += 1
        self.reward_sums[key] += t.reward

    def outcomes(self, state: State, action: int) -> list[dict]:
        total = self.pair_counts[state, action]
        return [
            {"next_state": successor, "count": count,
             "probability": count / total,
             "mean_reward": self.reward_sums[s, a, successor] / count}
            for (s, a, successor), count in self.transition_counts.items()
            if (s, a) == (state, action)
        ]

    def evaluate(self, states: Sequence[State], policy: Mapping[State, int],
                 sweeps: int = 2, gamma: float = 1.0) -> list[dict]:
        """Return V0 and every sweep; None denotes unsupported estimates.

        Missing policy pairs and estimates depending on them remain unknown.
        Only the previous sweep is read; terminal continuation is always zero.
        """
        values = {s: 0.0 if self.pair_counts[s, policy[s]] else None for s in states}
        history = [values.copy()]
        for _ in range(sweeps):
            previous = values
            values = {}
            for state in states:
                outcomes = self.outcomes(state, policy[state])
                terms = []
                for outcome in outcomes:
                    successor = outcome["next_state"]
                    continuation = 0.0 if successor == END else previous.get(successor)
                    if continuation is None:
                        terms = None
                        break
                    terms.append(outcome["probability"] * (
                        outcome["mean_reward"] + gamma * continuation))
                values[state] = sum(terms) if outcomes and terms is not None else None
            history.append(values.copy())
        return history
