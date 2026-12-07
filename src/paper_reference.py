"""Independent reference paper calculations, not verified handwritten originals.

The supplied decimal checkpoints are literal reference values. Old values and
successors below are transcribed independently, rather than obtained from any
learner. Fraction arithmetic checks the manual substitution for every update.
These references are used only for comparison, never to populate learner tables.
"""

from fractions import Fraction as F


def record(method, state, metric, value, *, action="", sweep_or_pass="", game="", step=""):
    return dict(method=method, state=state, action=action,
                sweep_or_pass=sweep_or_pass, game=game, step=step,
                metric=metric, value=float(value))


def reference_records() -> list[dict]:
    rows = []
    model = [("A", 1, "B", 2, F(2, 3), 0),
             ("A", 1, "END", 1, F(1, 3), -1),
             ("B", 0, "END", 2, 1, 0), ("C", 1, "D", 1, 1, 0),
             ("D", 1, "E", 1, 1, 0), ("E", 0, "END", 1, 1, 0)]
    pair_counts = {("A", 1): 3, ("B", 0): 2, ("C", 1): 1, ("D", 1): 1, ("E", 0): 1}
    for state in "ABCDE":
        for action in (0, 1):
            count = pair_counts.get((state, action), 0)
            rows.append(record("model_based", state, "pair_count", count, action=action))
            rows.append(record("model_based", state, "observed", bool(count), action=action))
    for state, action, successor, count, probability, reward in model:
        for metric, value in [("count", count), ("probability", probability), ("mean_reward", reward)]:
            rows.append(record("model_based", state, f"{metric}_to_{successor}", value, action=action))
    for sweep in range(3):
        for state in "ABCDE":
            rows.append(record("model_based", state, "value", F(-1, 3) if state == "A" and sweep else 0,
                               sweep_or_pass=sweep))
    visits = [(1, 1, "A", 1), (1, 2, "B", 1), (2, 1, "A", -1),
              (3, 1, "C", 0), (3, 2, "D", 0), (3, 3, "E", 0),
              (4, 1, "A", -1), (4, 2, "B", -1)]
    for game, step, state, value in visits:
        rows.append(record("monte_carlo", state, "return", value, sweep_or_pass=1, game=game, step=step))
    for state, count, value in [("A", 3, F(-1, 3)), ("B", 2, 0), ("C", 1, 0), ("D", 1, 0), ("E", 1, 0)]:
        rows.append(record("monte_carlo", state, "count", count, sweep_or_pass=1))
        rows.append(record("monte_carlo", state, "value", value, sweep_or_pass=1))

    # (game, step, state, action, reward); this schedule is independent of CSV loading.
    schedule = [(1, 1, "A", 1, 0), (1, 2, "B", 0, 1), (2, 1, "A", 1, -1),
                (3, 1, "C", 1, 0), (3, 2, "D", 1, 0), (3, 3, "E", 0, 0),
                (4, 1, "A", 1, 0), (4, 2, "B", 0, -1)]
    td_old = "0 0 0 0 0 0 -0.1 0.1 -0.08 -0.01 -0.073 0 0 0 -0.1657 0.091".split()
    q_old = "0 0 0 0 0 0 -0.1 0.1 -0.08 -0.01 -0.072 0 0 0 -0.1648 0.091".split()
    td_successor = "0 0 0 0 0 0 0.1 0 -0.01 0 0 0 0 0 0.091 0".split()
    q_successor = "0 0 0 0 0 0 0.1 0 0 0 0 0 0 0 0.091 0".split()
    td_new = "0 0.1 -0.1 0 0 0 -0.08 -0.01 -0.073 0.091 -0.1657 0 0 0 -0.14003 -0.0181".split()
    q_new = "0 0.1 -0.1 0 0 0 -0.08 -0.01 -0.072 0.091 -0.1648 0 0 0 -0.13922 -0.0181".split()
    for method, olds, successors, news in [("td", td_old, td_successor, td_new),
                                            ("q_learning", q_old, q_successor, q_new)]:
        for index, (game, step, state, action, reward) in enumerate(schedule * 2):
            old, successor, new = F(olds[index]), F(successors[index]), F(news[index])
            target = F(reward) + successor
            if old + F(1, 10) * (target - old) != new:
                raise ValueError("Reference arithmetic is inconsistent")
            for metric, value in [("old_value", old), ("reward", reward),
                                  ("successor_value", successor), ("target", target), ("new_value", new)]:
                rows.append(record(method, state, metric, value, action=action,
                                   sweep_or_pass=index // 8 + 1, game=game, step=step))
    for pass_number, a_value, b_value in [(1, "-0.08", "-0.01"), (2, "-0.14003", "-0.0181")]:
        for state in "ABCDE":
            value = F(a_value) if state == "A" else F(b_value) if state == "B" else 0
            rows.append(record("td", state, "value", value, sweep_or_pass=pass_number))
    for pass_number, a_value, b_value in [(1, "-0.08", "-0.01"), (2, "-0.13922", "-0.0181")]:
        for state in "ABCDE":
            for action in (0, 1):
                value = F(a_value) if (state, action) == ("A", 1) else F(b_value) if (state, action) == ("B", 0) else 0
                count = pair_counts.get((state, action), 0) * pass_number
                for metric, result in [("q_value", value), ("visit_count", count), ("observed", bool(count))]:
                    rows.append(record("q_learning", state, metric, result, action=action, sweep_or_pass=pass_number))
    return rows
