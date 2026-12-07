"""Run Part C: python -m src.paper_replay (from the repository root)."""

import argparse
import csv
import hashlib
import io
from dataclasses import asdict
from pathlib import Path

from .common import ACTIONS, ACTION_NAMES, END, fixed_policy
from .data_loading import load_paper_data
from .model_based import ModelBased
from .monte_carlo import MonteCarlo
from .paper_reference import record, reference_records
from .q_learning import QLearning
from .td import TDZero

ROOT = Path(__file__).resolve().parents[1]
KEY_FIELDS = ("method", "state", "action", "sweep_or_pass", "game", "step", "metric")
TOLERANCE = 1e-12


def compare_records(actual: list[dict], expected: list[dict]) -> list[dict]:
    def index(rows):
        result = {}
        for row in rows:
            key = tuple(row[field] for field in KEY_FIELDS)
            if key in result:
                raise ValueError(f"Duplicate comparison key: {key}")
            result[key] = row["value"]
        return result

    program, paper = index(actual), index(expected)
    rows = []
    for key in dict.fromkeys([*paper, *program]):
        paper_value, program_value = paper.get(key), program.get(key)
        difference = None if paper_value is None or program_value is None else program_value - paper_value
        rows.append(dict(zip(KEY_FIELDS, key), paper_value=paper_value,
                         program_value=program_value, difference=difference,
                         matches=difference is not None and abs(difference) <= TOLERANCE))
    return rows


def csv_text(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("Cannot export an empty report")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def replay(data_dir: Path, output_dir: Path) -> dict:
    states, episodes = load_paper_data(data_dir)
    transitions = [t for episode in episodes for t in episode]
    policy = {state: fixed_policy(observation[0]) for state, observation in states.items()}
    actual = []
    model = ModelBased()
    for t in transitions:
        model.observe(t)
    transition_rows = []
    for state in states:
        for action in ACTIONS:
            count = model.pair_counts[state, action]
            actual.append(record("model_based", state, "pair_count", count, action=action))
            actual.append(record("model_based", state, "observed", bool(count), action=action))
            outcomes = model.outcomes(state, action)
            base = dict(state=state, action=action, action_name=ACTION_NAMES[action], pair_count=count,
                        observed=bool(count))
            if not outcomes:
                transition_rows.append(dict(base, next_state="", count=0, probability="", mean_reward=""))
            for outcome in outcomes:
                transition_rows.append(dict(base, **outcome))
                for metric in ("count", "probability", "mean_reward"):
                    actual.append(record("model_based", state, f"{metric}_to_{outcome['next_state']}",
                                         outcome[metric], action=action))
    sweeps = model.evaluate(list(states), policy, sweeps=2, gamma=1.0)
    sweep_rows = []
    for sweep, values in enumerate(sweeps):
        for state, value in values.items():
            sweep_rows.append(dict(sweep=sweep, state=state, policy_action=policy[state],
                                   value=value, supported=value is not None))
            actual.append(record("model_based", state, "value", value, sweep_or_pass=sweep))

    mc = MonteCarlo(gamma=1.0)
    return_rows = []
    for episode in episodes:
        returns = mc.observe_episode(episode)
        for t, value in zip(episode, returns):
            return_rows.append(dict(game=t.game, step=t.step, state=t.state, action=t.action,
                                    next_state=t.next_state, reward=t.reward, full_return=value))
            actual.append(record("monte_carlo", t.state, "return", value,
                                 sweep_or_pass=1, game=t.game, step=t.step))
    mc_rows = []
    for state in states:
        visits = [row["full_return"] for row in return_rows if row["state"] == state]
        mc_rows.append(dict(state=state, returns="; ".join(map(str, visits)),
                            count=mc.counts[state], value=mc.values[state]))
        for metric, value in [("count", mc.counts[state]), ("value", mc.values[state])]:
            actual.append(record("monte_carlo", state, metric, value, sweep_or_pass=1))

    td, q = TDZero(alpha=0.1, gamma=1.0), QLearning(alpha=0.1, gamma=1.0)
    td_updates, q_updates, td_rows, q_rows = [], [], [], []
    for pass_number in (1, 2):
        for t in transitions:
            for method, learner, rows in [("td", td, td_updates), ("q_learning", q, q_updates)]:
                update = asdict(learner.update(t))
                rows.append(dict(pass_number=pass_number, game=t.game, step=t.step,
                                 state=t.state, action=t.action, action_name=ACTION_NAMES[t.action],
                                 next_state=t.next_state, terminated=t.terminated, **update))
                for metric, value in update.items():
                    actual.append(record(method, t.state, metric, value, action=t.action,
                                         sweep_or_pass=pass_number, game=t.game, step=t.step))
        for state in states:
            td_rows.append(dict(pass_number=pass_number, state=state,
                                visit_count=td.counts[state], value=td.values[state]))
            actual.append(record("td", state, "value", td.values[state], sweep_or_pass=pass_number))
            greedy = q.greedy_actions(state)
            greedy_name = "Tie" if len(greedy) > 1 else ACTION_NAMES[greedy[0]]
            for action in ACTIONS:
                count = q.counts[state, action]
                q_rows.append(dict(pass_number=pass_number, state=state, action=action,
                                   action_name=ACTION_NAMES[action], q_value=q.values[state, action],
                                   visit_count=count, observed=bool(count), greedy_action=greedy_name,
                                   estimate_status="Observed sample estimate" if count else "Unobserved: initialized zero"))
                for metric, value in [("q_value", q.values[state, action]),
                                      ("visit_count", count), ("observed", bool(count))]:
                    actual.append(record("q_learning", state, metric, value, action=action, sweep_or_pass=pass_number))
    comparison = compare_records(actual, reference_records())
    final_rows = []
    for state in states:
        greedy = q.greedy_actions(state)
        final_rows.append(dict(state=state, model_based_v2=sweeps[2][state],
                               monte_carlo=mc.values[state], td_pass2=td.values[state],
                               q_hit=q.values[state, 1], q_stick=q.values[state, 0],
                               hit_observed=bool(q.counts[state, 1]), stick_observed=bool(q.counts[state, 0]),
                               greedy_action="Tie" if len(greedy) > 1 else ACTION_NAMES[greedy[0]]))
    reports = {
        "transition_model.csv": transition_rows, "model_based_sweeps.csv": sweep_rows,
        "monte_carlo_returns.csv": return_rows, "monte_carlo_values.csv": mc_rows,
        "td_updates.csv": td_updates, "td_values.csv": td_rows,
        "q_updates.csv": q_updates, "q_values.csv": q_rows,
        "final_comparison.csv": final_rows, "paper_vs_program.csv": comparison,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in reports.items():
        (output_dir / filename).write_text(csv_text(rows), encoding="utf-8", newline="")
    failures = [row for row in comparison if not row["matches"]]
    text = ["HW7 Part C: exact fixed-history replay",
            "Reference status: reference paper calculations supplied in the request.",
            "Photograph coverage is partial; see paper/photo-review.md for manual review and corrections.",
            "A3/A4/A5 and Q-learning pass 2/final Q-table are not present in the supplied photographs.",
            "References are not a complete verified transcription of handwritten originals.",
            "Implementation preceded verification of handwritten originals; commit order cannot change that.",
            "No Part D simulation, exploration, or policy evaluation experiments were run.",
            "Input: 4 games, 8 transitions, 5 decision states; END is terminal only.",
            "gamma=1.0; alpha=0.1; initial V/Q=0; terminal continuation=0.",
            "Actions: 0=Stick, 1=Hit. Fixed policy: Hit below 20, otherwise Stick.",
            "Two synchronous model sweeps, one every-visit MC pass, two retained-table TD/Q passes."]
    for filename in ("paper-games.csv", "states.csv"):
        digest = hashlib.sha256((data_dir / filename).read_bytes()).hexdigest()
        text.append(f"SHA256 {filename}: {digest}")
    text.extend(["", "Calculation rules:",
                 "Model: count(s,a,next)/count(s,a); mean reward per (s,a,next).",
                 "V[k+1](s) = sum_next P(next|s,policy(s)) * (mean_reward + V[k](next)).",
                 "MC: G[t] = reward[t] + G[t+1], starting at zero after termination.",
                 "TD: new = old + 0.1 * (reward + successor_value - old).",
                 "Q: new = old + 0.1 * (reward + max_successor_q - old).",
                 "The successor_value column in q_updates.csv is the maximum over BOTH actions."])
    for filename, rows in reports.items():
        text.extend(["", f"=== {filename} ===", csv_text(rows).rstrip()])
    text.extend(["", "=== Model-based sweep substitutions ==="])
    for sweep in (1, 2):
        for state in states:
            terms = []
            for outcome in model.outcomes(state, policy[state]):
                successor = outcome["next_state"]
                continuation = 0.0 if successor == END else sweeps[sweep - 1][successor]
                terms.append(f"{outcome['probability']!r} * ({outcome['mean_reward']!r} + {continuation!r})")
            text.append(f"V{sweep}({state}) = {' + '.join(terms)} = {sweeps[sweep][state]!r}")
    text.extend(["", "=== Monte Carlo return substitutions ==="])
    for episode in episodes:
        for index, t in enumerate(episode):
            rewards = " + ".join(str(v.reward) for v in episode[index:])
            value = next(row["full_return"] for row in return_rows if (row["game"], row["step"]) == (t.game, t.step))
            text.append(f"Game {t.game}, step {t.step}, {t.state}: G = {rewards} = {value!r}")
    for name, rows in [("TD", td_updates), ("Q", q_updates)]:
        text.extend(["", f"=== {name} update substitutions ==="])
        for row in rows:
            text.append(f"Pass {row['pass_number']}, game {row['game']}, step {row['step']}, "
                        f"{row['state']}/{row['action_name']}: target = {row['reward']!r} + "
                        f"{row['successor_value']!r} = {row['target']!r}; new = {row['old_value']!r} "
                        f"+ 0.1 * ({row['target']!r} - {row['old_value']!r}) = {row['new_value']!r}")
    text.extend(["", "Interpretation:",
                 "Unobserved model pairs have blank probability/reward, not invented estimates.",
                 "Unobserved Q actions retain initialized zero; zero does not establish that an action is good.",
                 "At A's first update in pass 2, TD uses B's -0.01; Q uses max(-0.01, 0)=0.",
                 "Model/MC average all supplied outcomes; TD/Q depend on update order and repeated processing.",
                 "Q estimates action values and maximizes; the other methods evaluate the supplied policy.",
                 "Sample transition probabilities are empirical, not the true game probabilities.",
                 "Fixed-history replay verifies arithmetic, not exploration, learned policy quality, or convergence.",
                 f"Comparison: {len(comparison)} numeric checks, {len(failures)} mismatches; absolute tolerance {TOLERANCE}.",
                 f"Maximum absolute difference: {max((abs(row['difference']) for row in comparison if row['difference'] is not None), default=None)!r}.",
                 "Any mismatch remains in paper_vs_program.csv with both values and signed program-minus-paper difference.",
                 "Differences within tolerance are floating-point representation effects; internal values were not rounded."])
    transcript = "\n".join(text) + "\n"
    (output_dir / "replay.txt").write_text(transcript, encoding="utf-8", newline="")
    return dict(reports=reports, failures=failures, transcript=transcript)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "paper-replay")
    args = parser.parse_args()
    result = replay(args.data_dir, args.output_dir)
    print(result["transcript"], end="")
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
