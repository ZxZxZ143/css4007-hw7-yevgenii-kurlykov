"""Observation-only policies and stable, separate action random generators."""

import hashlib
import random


def action_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def action_rng(*parts):
    return random.Random(action_seed(*parts))


def threshold_action(observation, threshold):
    return int(observation[0] < threshold)


def greedy_actions(values, state):
    # get() must not insert defaultdict entries during frozen evaluation.
    qs = [values.get((state, a), 0.0) for a in (0, 1)]
    return [a for a in (0, 1) if qs[a] == max(qs)]


def choose_action(values, state, rng, epsilon=0.0):
    if epsilon > 0 and rng.random() < epsilon:
        return rng.choice((0, 1))
    return rng.choice(greedy_actions(values, state))


def learning_reward(raw_reward, terminated, truncated, safety_cutoff, scheme):
    if scheme not in ("standard", "draw_bonus"):
        raise ValueError("Unknown reward scheme")
    natural = terminated and not truncated and not safety_cutoff
    return 0.5 if scheme == "draw_bonus" and natural and raw_reward == 0 else raw_reward
