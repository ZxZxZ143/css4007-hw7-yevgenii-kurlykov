"""Strict loading of the supplied paper histories, without generating games."""

import csv
import math
from pathlib import Path

from .common import END, Transition, fixed_policy


def load_paper_data(data_dir: Path) -> tuple[dict, list[list[Transition]]]:
    with (data_dir / "states.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["label", "player_sum", "dealer_showing", "usable_ace"]:
            raise ValueError("Unexpected states.csv schema")
        states = {}
        for row in reader:
            label = row["label"]
            if not label or label == END or label in states:
                raise ValueError("Invalid or duplicate state label")
            ace = int(row["usable_ace"])
            player_sum, dealer = int(row["player_sum"]), int(row["dealer_showing"])
            if ace not in (0, 1) or not 1 <= dealer <= 10 or not 12 <= player_sum <= 21:
                raise ValueError("Invalid paper observation")
            states[label] = (player_sum, dealer, bool(ace))
    episodes = []
    with (data_dir / "paper-games.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["game", "step", "state", "action", "next_state", "reward", "terminated"]:
            raise ValueError("Unexpected paper-games.csv schema")
        for row in reader:
            if row["terminated"] not in ("true", "false"):
                raise ValueError("Invalid terminal flag")
            t = Transition(int(row["game"]), int(row["step"]), row["state"],
                           int(row["action"]), row["next_state"], float(row["reward"]),
                           row["terminated"] == "true")
            if t.state not in states or (t.next_state != END and t.next_state not in states):
                raise ValueError("Unknown state label")
            if not math.isfinite(t.reward) or t.reward not in (-1, 0, 1):
                raise ValueError("Invalid reward")
            if not t.terminated and t.reward != 0:
                raise ValueError("A nonterminal hit must have zero reward")
            if t.action != fixed_policy(states[t.state][0]):
                raise ValueError("History does not follow the fixed policy")
            if not episodes or t.game != episodes[-1][0].game:
                if t.game != len(episodes) + 1 or t.step != 1:
                    raise ValueError("Games must be ordered and numbered from one")
                if episodes and not episodes[-1][-1].terminated:
                    raise ValueError("Previous episode is incomplete")
                episodes.append([])
            episode = episodes[-1]
            if t.step != len(episode) + 1:
                raise ValueError("Steps must be contiguous and ordered")
            if episode and (episode[-1].terminated or episode[-1].next_state != t.state):
                raise ValueError("Broken episode continuity")
            episode.append(t)
    if not episodes or not episodes[-1][-1].terminated:
        raise ValueError("Final episode is incomplete")
    if len(states) != 5 or len(episodes) != 4 or sum(map(len, episodes)) != 8:
        raise ValueError("Paper replay requires five states, four games and eight transitions")
    return states, episodes
