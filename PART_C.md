# Part C: fixed-history paper replay

## Status and provenance

Part C is implemented and checked against **reference paper calculations**
supplied in the implementation request. The six original photographs have now
been reviewed and copied unchanged into `paper/part-a/` and `paper/part-b/`.
They contain four unique pages. Legible numerical results agree with the
references, but coverage is partial: A3/A4/A5 and Q-learning pass 2/final Q-table
are absent. Ambiguous handwriting is not treated as verified. See the
[photo review and separate corrections](paper/photo-review.md).

Implementation began before the photos were committed in `b754f46`.
Committing the implementation later does not establish compliance with the
paper-before-implementation requirement.

No Part D simulations or training experiments are included. No Gymnasium or RL
library is required. The original README and both supplied CSV files are unchanged.

## Reproduce

Validated with Python 3.13.12 and pytest 9.1.1. From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m src.paper_replay
python -m pytest -q
```

The runtime uses only the standard library; pytest is needed only for tests.
One replay command writes all reports to `outputs/paper-replay/` and prints the
complete transcript. It exits with a nonzero status if any reference comparison
fails. Invalid input raises an error before generating reports. Optional
`--data-dir PATH` and `--output-dir PATH` arguments support isolated replay runs.
Default paths are resolved relative to the source repository, not the current
working directory. Repeating a replay replaces its reports deterministically.

## Files and boundaries

| File | Responsibility |
| --- | --- |
| `src/common.py` | Transition/update records, terminal marker, actions and fixed policy |
| `src/data_loading.py` | CSV validation, observation metadata, ordered complete episodes |
| `src/model_based.py` | Empirical counts, probabilities, mean rewards and synchronous policy evaluation |
| `src/monte_carlo.py` | Incremental every-visit evaluation of complete episodes |
| `src/td.py` | One online TD(0) update per transition |
| `src/q_learning.py` | One online Q-learning update per transition and greedy ties |
| `src/paper_reference.py` | Independent reference checkpoints and exact rational manual substitutions |
| `src/paper_replay.py` | Orchestration, report generation, reference comparison and CLI |
| `tests/test_paper_replay.py` | Input, arithmetic, reporting and adversarial algorithm checks |

The learners do not load CSV files or format reports. They consume observations,
actions, rewards and successor observations. Reuse an instance to retain its
tables across episodes or passes. The model accepts an explicit policy;
Monte Carlo accepts complete episodes; TD/Q accept individual transitions.
Both Blackjack action labels are retained in Q-learning, even when unobserved.
The algorithms accept other hashable observation encodings for future work,
without implementing Part D here. Normalize terminal successors to `END`.

## Replay contract

- Input: exactly four games, eight transitions and five decision states A–E.
  CSV order, sequential game/step numbers and episode continuity are validated.
- `END` is not a playable state. Terminal continuation is always zero.
- Actions: `0 = Stick`, `1 = Hit`; fixed policy: hit below 20, otherwise stick.
- Discount: 1.0; TD/Q learning rate: 0.1; initial supported V and all Q values: zero.
- Model: estimate each observed triple's mean reward separately, including both
  rewards at B, then perform two synchronous fixed-policy sweeps from V0.
  Read only the previous sweep. No maximization is performed.
- Monte Carlo: process each game once, calculate full returns backwards, then
  record every visit in the original order and average all visits.
- TD/Q: process all eight transitions twice, updating immediately and retaining
  tables between games and passes. Q starts with its own fresh table.
- No rounding occurs during computation or CSV export. Decimal display artifacts
  such as `-0.14003000000000002` are retained, not silently replaced by references.

Unobserved model actions have zero counts, `observed=False` and blank probability
and mean reward fields. For future data with missing policy support, model
evaluation returns `None` for unsupported values and propagates unknown
successor estimates. MC reports only states with observed complete returns.
Unobserved Q actions retain initialized zero and are explicitly marked as
unobserved. A greedy action chosen because of such a zero is not evidence that
the action is good.

## Reports

All reports are under `outputs/paper-replay/`:

| Report | Contents |
| --- | --- |
| `transition_model.csv` | Pair counts, triple counts, probabilities, mean rewards and unobserved pairs |
| `model_based_sweeps.csv` | V0, V1 and V2 with fixed-policy actions |
| `monte_carlo_returns.csv` | Full return for every nonterminal visit |
| `monte_carlo_values.csv` | Individual returns, visit counts and averages |
| `td_updates.csv` | All 16 updates, including old/reward/successor/target/new values |
| `td_values.csv` | Value tables and cumulative counts after each pass |
| `q_updates.csv` | All 16 updates; `successor_value` is maximum successor Q over both actions |
| `q_values.csv` | Both actions after each pass, cumulative visits, observation status and greedy ties |
| `final_comparison.csv` | Side-by-side final V/Q values and action observation status |
| `paper_vs_program.csv` | Reference/program values, signed differences and match flags |
| `replay.txt` | Full readable report, input SHA256 hashes, formulas and numeric substitutions |

`paper_vs_program.csv` uses absolute tolerance `1e-12`, with no relative
tolerance. It compares model counts/probabilities/rewards and all three value
tables, MC returns/counts/averages, all five numerical fields of each TD/Q
update, final pass values and Q visit/status fields. References are not used
as learner inputs. The supplied decimal checkpoints are stored independently;
missing manual intermediate targets are calculated using exact `Fraction`
arithmetic from separately specified old values and successor values.
Missing or unexpected comparison records also fail. All mismatches remain
visible with both values; they are never suppressed or overwritten.

The [verification record](outputs/paper-replay/verification.md) records the
separate check against tables in the latest request and the photograph byte
checks. It is a review artifact; the replay regenerates the 11 numerical
reports/transcript listed above without removing this review record.

## Validation and interpretation

Validation completed with **19 passing tests** and **301 matching numerical
checks**, with zero mismatches. The maximum absolute difference is
`2.7755575615628914e-17`, below the absolute tolerance of `1e-12`.
Counts by method are 53 model-based, 18 MC, 90 TD and 140 Q-learning checks.
These counts refer to reference-versus-program checks, not to the number of
individually legible handwritten entries. Tests include a nonzero chain evaluated in an
order that exposes in-place model updates, repeated visits to the same state
within an MC episode, discounted returns, poisoned terminal table entries,
missing policy support, untried Q actions, corrupt histories, pass retention,
all update checkpoints, deterministic output and unchanged input files.

| State | Model V2 | MC | TD pass 2 | Q(Hit) | Q(Stick) | Greedy action |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A | -1/3 | -1/3 | -0.14003 | -0.13922 | 0 (unobserved) | Stick |
| B | 0 | 0 | -0.0181 | 0 (unobserved) | -0.0181 | Hit |
| C | 0 | 0 | 0 | 0 | 0 (unobserved) | Tie |
| D | 0 | 0 | 0 | 0 | 0 (unobserved) | Tie |
| E | 0 | 0 | 0 | 0 (unobserved) | 0 | Tie |

These decimal summaries are for reading; generated CSV files preserve actual
floating-point results. Model/MC aggregate the supplied outcomes. TD/Q retain
the effects of update order and repeated processing. At A's first update in
pass 2, TD uses B's value of -0.01, whereas Q uses `max(-0.01, 0) = 0`.
This explains their different final values. The unobserved zeros at A/Stick
and B/Hit do not establish policy quality. Empirical probabilities from four
constructed histories do not establish true game probabilities. This replay
checks arithmetic; it does not test exploration or improvement over a baseline.
