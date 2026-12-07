"""Shared data types; algorithms consume transitions, never environment internals."""

from dataclasses import dataclass
from typing import Hashable

State = Hashable
END = "END"
STICK = 0
HIT = 1
ACTIONS = (STICK, HIT)
ACTION_NAMES = {STICK: "Stick", HIT: "Hit"}


@dataclass(frozen=True)
class Transition:
    game: int
    step: int
    state: State
    action: int
    next_state: State
    reward: float
    terminated: bool

    def __post_init__(self):
        if self.action not in ACTIONS:
            raise ValueError("Unknown action")
        if self.state == END:
            raise ValueError("END cannot be a decision state")
        if self.terminated != (self.next_state == END):
            raise ValueError("Terminal transitions must use END")


@dataclass(frozen=True)
class Update:
    old_value: float
    reward: float
    successor_value: float
    target: float
    new_value: float


def fixed_policy(player_sum: int) -> int:
    return HIT if player_sum < 20 else STICK
