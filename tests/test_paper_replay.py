"""Arithmetic checkpoints and adversarial cases the supplied history cannot expose."""

import csv
import shutil
from pathlib import Path

import pytest

from src.common import END, HIT, STICK, Transition
from src.data_loading import load_paper_data
from src.model_based import ModelBased
from src.monte_carlo import MonteCarlo
from src.paper_replay import ROOT, compare_records, replay
from src.q_learning import QLearning
from src.td import TDZero

ABS = 1e-12


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return replay(ROOT / "data", tmp_path_factory.mktemp("replay"))


def test_input_order_and_observations():
    states, episodes = load_paper_data(ROOT / "data")
    assert list(states) == list("ABCDE")
    assert states == {"A": (18, 6, False), "B": (20, 6, False),
                      "C": (17, 6, True), "D": (17, 6, False), "E": (21, 6, False)}
    assert [len(episode) for episode in episodes] == [2, 1, 3, 2]
    assert [(t.game, t.step, t.state, t.action, t.next_state, t.reward, t.terminated)
            for episode in episodes for t in episode] == [
        (1, 1, "A", 1, "B", 0, False), (1, 2, "B", 0, END, 1, True),
        (2, 1, "A", 1, END, -1, True), (3, 1, "C", 1, "D", 0, False),
        (3, 2, "D", 1, "E", 0, False), (3, 3, "E", 0, END, 0, True),
        (4, 1, "A", 1, "B", 0, False), (4, 2, "B", 0, END, -1, True)]
    assert END not in states


@pytest.mark.parametrize("before,after", [
    ("1,1,A,1,B,0,false", "1,2,A,1,B,0,false"),
    ("1,1,A,1,B,0,false", "1,1,A,1,Z,0,false"),
    ("1,2,B,0,END,1,true", "1,2,B,0,END,1,false"),
    ("4,2,B,0,END,-1,true", "4,2,B,0,END,-1,TRUE"),
    ("4,2,B,0,END,-1,true", "4,2,B,0,A,0,false"),
])
def test_loader_rejects_corrupt_history(tmp_path, before, after):
    for filename in ("states.csv", "paper-games.csv"):
        shutil.copyfile(ROOT / "data" / filename, tmp_path / filename)
    path = tmp_path / "paper-games.csv"
    path.write_text(path.read_text().replace(before, after), encoding="utf-8")
    with pytest.raises(ValueError):
        load_paper_data(tmp_path)


def test_empirical_model_and_unobserved_pairs(result):
    rows = result["reports"]["transition_model.csv"]
    observed = [row for row in rows if row["observed"]]
    assert len(observed) == 6
    a = [row for row in observed if row["state"] == "A"]
    assert [row["count"] for row in a] == [2, 1]
    assert [row["probability"] for row in a] == pytest.approx([2 / 3, 1 / 3], rel=0, abs=ABS)
    assert [row["mean_reward"] for row in a] == [0, -1]
    b = next(row for row in observed if row["state"] == "B")
    assert (b["count"], b["probability"], b["mean_reward"]) == (2, 1, 0)
    assert sum(not row["observed"] for row in rows) == 5
    assert all(row["probability"] == row["mean_reward"] == "" for row in rows if not row["observed"])
    for state in "ABCDE":
        assert sum(row["probability"] for row in observed if row["state"] == state) == pytest.approx(1, rel=0, abs=ABS)


def test_synchronous_sweeps_on_nonzero_chain():
    model = ModelBased()
    model.observe(Transition(1, 1, "A", HIT, "B", 0, False))
    model.observe(Transition(1, 2, "B", STICK, END, 1, True))
    # B is deliberately evaluated before A; an in-place sweep would give A=1.
    history = model.evaluate(["B", "A"], {"A": HIT, "B": STICK})
    assert history == [{"B": 0, "A": 0}, {"B": 1, "A": 0}, {"B": 1, "A": 1}]


def test_model_missing_policy_pair_remains_unknown():
    model = ModelBased()
    model.observe(Transition(1, 1, "A", HIT, "B", 0, False))
    history = model.evaluate(["A", "B"], {"A": HIT, "B": STICK})
    assert history[0]["B"] is None
    assert history[1] == {"A": None, "B": None}


def test_paper_mc_returns(result):
    rows = result["reports"]["monte_carlo_returns.csv"]
    assert [row["full_return"] for row in rows] == [1, 1, -1, 0, 0, 0, -1, -1]
    values = result["reports"]["monte_carlo_values.csv"]
    assert [row["count"] for row in values] == [3, 2, 1, 1, 1]
    assert [row["value"] for row in values] == pytest.approx([-1 / 3, 0, 0, 0, 0], rel=0, abs=ABS)


def test_mc_counts_every_visit_and_discounted_return():
    learner = MonteCarlo(gamma=0.5)
    values = learner.observe_episode([Transition(1, 1, "A", HIT, "A", 0, False),
                                      Transition(1, 2, "A", STICK, END, 1, True)])
    assert values == [0.5, 1]
    assert learner.counts["A"] == 2
    assert learner.values["A"] == 0.75
    with pytest.raises(ValueError):
        learner.observe_episode([Transition(2, 1, "A", HIT, "B", 0, False)])


@pytest.mark.parametrize("filename,expected", [
    ("td_updates.csv", [0, .1, -.1, 0, 0, 0, -.08, -.01, -.073, .091, -.1657, 0, 0, 0, -.14003, -.0181]),
    ("q_updates.csv", [0, .1, -.1, 0, 0, 0, -.08, -.01, -.072, .091, -.1648, 0, 0, 0, -.13922, -.0181]),
])
def test_all_online_updates_and_pass_retention(result, filename, expected):
    rows = result["reports"][filename]
    assert len(rows) == 16
    assert [row["pass_number"] for row in rows] == [1] * 8 + [2] * 8
    assert [row["new_value"] for row in rows] == pytest.approx(expected, rel=0, abs=ABS)
    assert rows[8]["old_value"] == pytest.approx(-.08, rel=0, abs=ABS)
    assert rows[9]["old_value"] == pytest.approx(-.01, rel=0, abs=ABS)
    assert all(row["successor_value"] == 0 for row in rows if row["terminated"])


@pytest.mark.parametrize("learner_type", [TDZero, QLearning])
def test_terminal_continuation_ignores_poisoned_end_table(learner_type):
    learner = learner_type(alpha=0.1, gamma=0.7)
    if learner_type is TDZero:
        learner.values[END] = 999
    else:
        learner.values[END, STICK] = learner.values[END, HIT] = 999
    update = learner.update(Transition(1, 1, "A", STICK, END, -1, True))
    assert (update.successor_value, update.target, update.new_value) == (0, -1, -.1)


def test_q_includes_untried_action_and_marks_it_unobserved(result):
    learner = QLearning()
    learner.values["B", STICK] = -.01
    learner.values["A", HIT] = -.08
    update = learner.update(Transition(1, 1, "A", HIT, "B", 0, False))
    assert update.successor_value == 0
    assert update.new_value == pytest.approx(-.072, rel=0, abs=ABS)
    assert learner.counts["B", HIT] == 0
    rows = [row for row in result["reports"]["q_values.csv"] if row["pass_number"] == 2]
    assert {row["state"]: row["greedy_action"] for row in rows} == {
        "A": "Stick", "B": "Hit", "C": "Tie", "D": "Tie", "E": "Tie"}
    assert sum(not row["observed"] for row in rows) == 5
    assert all(row["q_value"] == 0 and row["visit_count"] == 0
               and "Unobserved" in row["estimate_status"] for row in rows if not row["observed"])


def test_reference_comparison_covers_all_intermediate_fields(result):
    comparison = result["reports"]["paper_vs_program.csv"]
    assert not result["failures"]
    assert all(row["matches"] and abs(row["difference"]) <= ABS for row in comparison)
    for method in ("td", "q_learning"):
        for metric in ("old_value", "reward", "successor_value", "target", "new_value"):
            assert sum(row["method"] == method and row["metric"] == metric for row in comparison) == 16
    assert sum(row["method"] == "model_based" and row["metric"].startswith("probability_to_")
               for row in comparison) == 6


def test_comparison_preserves_mismatches_and_missing_records():
    reference = dict(method="td", state="A", action=1, sweep_or_pass=1,
                     game=1, step=1, metric="new_value", value=.1)
    actual = dict(reference, value=.2)
    row = compare_records([actual], [reference])[0]
    assert not row["matches"]
    assert row["paper_value"] == .1 and row["program_value"] == .2
    assert row["difference"] == .1
    assert not compare_records([], [reference])[0]["matches"]
    assert not compare_records([actual], [])[0]["matches"]


def test_outputs_are_complete_deterministic_and_leave_inputs_unchanged(tmp_path):
    before = {p.name: p.read_bytes() for p in (ROOT / "data").glob("*.csv")}
    replay(ROOT / "data", tmp_path)
    expected = {"transition_model.csv", "model_based_sweeps.csv", "monte_carlo_returns.csv",
                "monte_carlo_values.csv", "td_updates.csv", "td_values.csv", "q_updates.csv",
                "q_values.csv", "final_comparison.csv", "paper_vs_program.csv", "replay.txt"}
    assert {p.name for p in tmp_path.iterdir()} == expected
    first = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert all(b"\r" not in content for content in first.values())
    replay(ROOT / "data", tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == first
    assert {p.name: p.read_bytes() for p in (ROOT / "data").glob("*.csv")} == before
    with (tmp_path / "paper_vs_program.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["method", "state", "action", "sweep_or_pass", "game", "step",
                                     "metric", "paper_value", "program_value", "difference", "matches"]
        assert all(row["matches"] == "True" for row in reader)
    transcript = (tmp_path / "replay.txt").read_text(encoding="utf-8")
    assert "Photograph coverage is partial" in transcript
    assert "not a complete verified transcription" in transcript
    assert "Maximum absolute difference:" in transcript
