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

    def evaluate_until_converged(self, states, policy, tolerance=1e-6,
                                 max_sweeps=10_000, gamma=1.0):
        """Evaluate a compiled empirical model; unknown support is never zero.

        Convergence refers to the supported subproblem. Full convergence also
        requires every requested state to have a supported value. The sparse
        adjacency is built once, not rescanned for each state in each sweep.
        """
        adjacency = defaultdict(list)
        for (state, action, successor), count in self.transition_counts.items():
            if action == policy[state]:
                adjacency[state].append((successor, count / self.pair_counts[state, action],
                                         self.reward_sums[state, action, successor] / count))
        direct = {s for s in states if not self.pair_counts[s, policy[s]]}
        unsupported = set(direct)
        while True:
            affected = {s for s in states if any(n != "END" and n in unsupported
                        for n, _, _ in adjacency[s])}
            if affected <= unsupported:
                break
            unsupported |= affected
        values = {s: None if s in unsupported else 0.0 for s in states}
        supported = [s for s in states if s not in unsupported]
        residual = None
        iterations = 0
        for iterations in range(1, max_sweeps + 1):
            if not supported:
                iterations = 0
                break
            previous = values
            values = {s: None for s in unsupported}
            for state in supported:
                values[state] = sum(p * (r + gamma * (0.0 if n == "END" else previous[n]))
                                    for n, p, r in adjacency[state])
            residual = max(abs(values[s] - previous[s]) for s in supported)
            if residual <= tolerance:
                break
        supported_converged = residual is not None and residual <= tolerance
        return values, dict(sweeps=iterations, residual=residual,
                            supported_converged=supported_converged,
                            converged=supported_converged and not unsupported,
                            unsupported_policy_pairs=len(direct),
                            successor_affected=len(unsupported - direct),
                            direct_unsupported=sorted(direct),
                            propagated_unsupported=sorted(unsupported - direct))
