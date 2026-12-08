"""Gymnasium is used only for public reset/step observations and rewards."""

import gzip
import json
from pathlib import Path

from .common import END, Transition
from .blackjack_policies import learning_reward
from .experiment_io import write_csv


def make_environment():
    import gymnasium as gym
    return gym.make("Blackjack-v1", natural=False, sab=False)


def observation(value):
    return int(value[0]), int(value[1]), bool(value[2])


def transition(row):
    successor = END if row["normalized_successor"] == END else tuple(row["normalized_successor"])
    return Transition(row["game"], row["step"], tuple(row["observation"]), row["action"],
                      successor, row["learning_reward"], row["terminated"])


def play_run(path, config, choose, on_transition=None, environment_factory=make_environment):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    env = environment_factory()
    summaries = []
    try:
        with gzip.open(path / "transitions.jsonl.gz", "wt", encoding="utf-8", compresslevel=3, newline="") as log:
            for game in range(1, config["games"] + 1):
                initial, _ = env.reset(seed=config["seed"]) if game == 1 else env.reset()
                state = observation(initial)
                total_raw = total_learning = 0.0
                for step in range(1, config.get("action_limit", 100) + 1):
                    action = choose(state)
                    next_obs, raw, terminated, truncated, _ = env.step(action)
                    next_obs = observation(next_obs)
                    terminated, truncated = bool(terminated), bool(truncated)
                    cutoff = step == config.get("action_limit", 100) and not (terminated or truncated)
                    reward = learning_reward(float(raw), terminated, truncated, cutoff, config["reward_scheme"])
                    row = dict(experiment=config["experiment"], policy=config["policy"], seed=config["seed"],
                               game=game, step=step, observation=state, action=action, raw_reward=float(raw),
                               learning_reward=reward, next_observation=next_obs,
                               normalized_successor=END if terminated else next_obs,
                               terminated=terminated, truncated=truncated, safety_cutoff=cutoff)
                    log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                    if on_transition:
                        on_transition(transition(row))
                    total_raw += float(raw)
                    total_learning += reward
                    state = next_obs
                    if terminated or truncated or cutoff:
                        complete = terminated and not truncated and not cutoff
                        outcome = ("win" if raw > 0 else "loss" if raw < 0 else "draw") if complete else "excluded"
                        summaries.append(dict(game=game, actions=step, outcome=outcome,
                                              raw_return=total_raw, learning_return=total_learning,
                                              completed=complete, terminated=terminated,
                                              truncated=truncated, safety_cutoff=cutoff))
                        break
    finally:
        env.close()
    write_csv(path / "episodes.csv", summaries)
    return summaries


def episode_metrics(rows):
    completed = [r for r in rows if r["outcome"] in ("win", "loss", "draw")]
    count = len(completed)
    wins, losses, draws = [sum(r["outcome"] == outcome for r in completed) for outcome in ("win", "loss", "draw")]
    truth = lambda value: str(value).lower() == "true"
    return dict(requested_games=len(rows), completed_games=count, wins=wins, losses=losses, draws=draws,
                truncated_games=sum(truth(r["truncated"]) for r in rows),
                safety_cutoffs=sum(truth(r["safety_cutoff"]) for r in rows),
                excluded_games=len(rows) - count,
                win_rate=wins / count if count else None, loss_rate=losses / count if count else None,
                draw_rate=draws / count if count else None,
                mean_raw_reward=(wins - losses) / count if count else None,
                mean_draw_bonus_utility=(wins + .5 * draws - losses) / count if count else None)
