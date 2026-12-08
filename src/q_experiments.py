"""Online Q training, safe table persistence, frozen evaluation and block data."""

import hashlib
import json

from .blackjack_env import episode_metrics, play_run
from .blackjack_policies import action_rng, action_seed, choose_action, greedy_actions, threshold_action
from .experiment_io import grid, state_fields, state_from, write_csv, write_json, read_csv
from .q_learning import QLearning


def table_fingerprint(learner):
    return hashlib.sha256(repr((sorted(learner.values.items()), sorted(learner.counts.items()))).encode()).hexdigest()


def save_q(path, learner):
    rows = []
    states = set(s for s, _ in learner.counts)
    for state in grid(states):
        greedy = greedy_actions(learner.values, state)
        for action in (0, 1):
            count = learner.counts[state, action]
            rows.append(dict(**state_fields(state), action=action, q_value=learner.values.get((state, action), 0.0),
                             visits=count, observed=bool(count), greedy_actions="|".join(map(str, greedy)),
                             state_observed=bool(sum(learner.counts[state, a] for a in (0, 1)))))
    write_csv(path / "q_values.csv", rows)


def load_q(path):
    learner = QLearning()
    for row in read_csv(path / "q_values.csv"):
        # Unvisited display-grid entries are not inserted into learned tables.
        if int(row["visits"]):
            key = (state_from(row), int(row["action"]))
            learner.values[key] = float(row["q_value"])
            learner.counts[key] = int(row["visits"])
    return learner


def blocks(rows, size=1000):
    result = []
    for start in range(0, len(rows), size):
        block = rows[start:start + size]
        metrics = episode_metrics(block)
        complete = [r for r in block if r["outcome"] != "excluded"]
        result.append(dict(start_game=start + 1, end_game=start + len(block), **metrics,
                           mean_learning_reward=sum(float(r["learning_return"]) for r in complete) / len(complete) if complete else None))
    return result


def train_q(path, config):
    learner = QLearning(alpha=.1, gamma=1.0)
    rng = action_rng("training", config["policy"], config["seed"])
    rows = play_run(path, config, lambda s: choose_action(learner.values, s, rng, config["epsilon"]), learner.update)
    save_q(path, learner)
    write_csv(path / "blocks.csv", blocks(rows))
    write_json(path / "summary.json", dict(config=config, metrics=episode_metrics(rows),
               action_rng_seed=action_seed("training", config["policy"], config["seed"]),
               blocks=1000, learned_state_actions=sum(count > 0 for count in learner.counts.values())))


def frozen_evaluate(path, config, learner=None, threshold=None):
    rng = action_rng("evaluation", config["policy"], config["seed"])
    before = table_fingerprint(learner) if learner else None
    decisions = dict(unvisited_state_decisions=0, unvisited_action_decisions=0)

    def choose(state):
        if learner is None:
            return threshold_action(state, threshold)
        action = choose_action(learner.values, state, rng, 0.0)
        decisions["unvisited_state_decisions"] += int(not any(learner.counts.get((state, a), 0) for a in (0, 1)))
        decisions["unvisited_action_decisions"] += int(not learner.counts.get((state, action), 0))
        return action

    rows = play_run(path, config, choose)
    after = table_fingerprint(learner) if learner else None
    if before != after:
        raise AssertionError("Frozen evaluation mutated the training table")
    summary = dict(config=config, metrics=dict(**episode_metrics(rows), **decisions),
                   q_fingerprint_before=before, q_fingerprint_after=after,
                   action_rng_seed=action_seed("evaluation", config["policy"], config["seed"]),
                   unknown_state_behavior="both Q=0; seeded uniform greedy tie; no insertion")
    write_json(path / "summary.json", summary)
    return summary
