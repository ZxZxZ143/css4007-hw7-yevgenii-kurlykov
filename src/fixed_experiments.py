"""Fit existing Part C learners to the same saved complete/incomplete histories."""

from collections import Counter

from .blackjack_env import transition
from .blackjack_policies import threshold_action
from .experiment_io import episodes, grid, state_fields, write_csv, write_json, digest
from .model_based import ModelBased
from .monte_carlo import MonteCarlo
from .td import TDZero


def fit_fixed(path, threshold, checkpoints):
    model, mc, td = ModelBased(), MonteCarlo(), TDZero()
    visits = Counter()
    domain = set()
    for episode in episodes(path / "transitions.jsonl.gz"):
        transitions = [transition(row) for row in episode]
        for t in transitions:
            visits[t.state] += 1
            domain.add(t.state)
            if not t.terminated:
                domain.add(t.next_state)
            model.observe(t)
            td.update(t)
        last = episode[-1]
        if last["terminated"] and not (last["truncated"] or last["safety_cutoff"]):
            mc.observe_episode(transitions)
        checkpoint = last["game"]
        if checkpoint not in checkpoints:
            continue
        folder = path / f"checkpoint-{checkpoint}"
        policy = {s: threshold_action(s, threshold) for s in domain}
        values, convergence = model.evaluate_until_converged(sorted(domain), policy)
        convergence["evaluation_domain"] = "observed source states and nonterminal successors"
        convergence["domain_size"] = len(domain)
        write_json(folder / "model_convergence.json", convergence)
        value_rows, model_rows = [], []
        for state in grid(domain):
            for method, estimates, count in [("model_based", values, visits[state]),
                                              ("monte_carlo", mc.values, mc.counts[state]),
                                              ("td", td.values, td.counts[state])]:
                value = estimates.get(state) if count else None
                status = "observed" if value is not None else "missing"
                if state in convergence["direct_unsupported"] and method == "model_based":
                    status = "unsupported_policy_pair"
                if state in convergence["propagated_unsupported"] and method == "model_based":
                    status = "unsupported_successor"
                value_rows.append(dict(checkpoint=checkpoint, method=method, **state_fields(state),
                                       value=value, visits=count, source_visits=visits[state], status=status))
            for action in (0, 1):
                outcomes = model.outcomes(state, action) if model.pair_counts[state, action] else []
                base = dict(**state_fields(state), action=action, pair_count=model.pair_counts[state, action],
                            observed=bool(model.pair_counts[state, action]))
                if not outcomes:
                    model_rows.append(dict(base, next_state="", count=0, probability=None, mean_reward=None))
                for outcome in outcomes:
                    model_rows.append(dict(base, **outcome))
        write_csv(folder / "values.csv", value_rows)
        write_csv(folder / "transition_model.csv", model_rows)
        write_json(folder / "parameters.json", dict(checkpoint=checkpoint, gamma=1.0, alpha=.1,
                   policy=f"hit_below_{threshold}", initialization=0,
                   input_sha256=digest(path / "transitions.jsonl.gz"),
                   history_passes=1, common_history_for_all_three_methods=True,
                   incomplete_mc_episodes="excluded", cutoff_td_model="bootstrap/empirical nonterminal transition"))
