# Part D: simulated Blackjack experiments

## Reproduction

From the repository root, create an isolated Python environment and install the
recorded dependencies. The exact installed dependency set is in
`requirements-lock.txt`; the direct dependencies are in `requirements.txt`.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m src.part_d all --smoke
.venv/Scripts/python.exe -m src.part_d all
```

Full results go to `outputs/part-d/`; smoke results go to
`outputs/part-d-smoke/` and are never included in full tables. Both modes run
the complete collection/training/evaluation/report/audit flow. Smoke uses
100 fixed games, 200 training games, 100 evaluation games and checkpoints
10/50/100. Full mode uses the specified 10,000/50,000/10,000 games and
100/1,000/10,000 checkpoints.

Separate stages:

```powershell
.venv/Scripts/python.exe -m src.part_d fixed
.venv/Scripts/python.exe -m src.part_d train
.venv/Scripts/python.exe -m src.part_d evaluate
.venv/Scripts/python.exe -m src.part_d report
.venv/Scripts/python.exe -m src.part_d verify
```

The report stage reads existing data without retraining. Completed runs with
matching configuration are reused. Conflicting or incomplete existing runs
raise an error rather than silently overwrite data. Use `--output-dir PATH`
for a separate reproduction; this prevents accidental mixing of runs.
Imports do not run experiments. No GPU or API key is used.

## Design and experiment matrix

The environment is `gym.make("Blackjack-v1", natural=False, sab=False)`.
Only public `reset`/`step` observations, rewards and flags are used. No policy,
learner or verifier reads hidden cards or environment internals. Observations
are `(player_sum, dealer_showing, usable_ace)` with all returned decision
observations retained, including sums below 12. A 4–21 by 1–10 by ace display
grid includes explicit missing cells; it is not a restriction on learning.

| Stage | Required assignment | Additional experiments | Total full games |
| --- | --- | --- | ---: |
| Fixed-policy data | Hit below 20 | Hit below 17, including soft 17 | 60,000 |
| Q training | Standard rewards, epsilon 0.2 and 0 | Draw bonus, epsilon 0.2 and 0 | 600,000 |
| Frozen evaluation | Fixed 20 and both standard-Q series | Fixed 17 and both bonus-Q series | 180,000 |

Each series uses training seeds 11, 22 and 33. Fixed policies each collect
10,000 games per seed. Each of the 12 Q tables starts fresh and trains for
50,000 games. All six evaluation policies play 10,000 new games for each
paired evaluation seed: 11→1011, 22→1022, 33→1033. Baselines are evaluated once
per evaluation seed and reused in comparisons. Every run has a separate
environment, seeded only on its first reset; subsequent resets continue its
random sequence. Equal evaluation seeds do not imply identical deals because
different actions consume random cards differently.

Action RNG seeds are unsigned big-endian integers from the first eight bytes
of SHA256 of `phase|policy|seed`; phase is `training` or `evaluation`, and policy
is the exact directory identifier, such as `q_standard_eps0.2`. The seeded
generator is Python `random.Random`. No built-in randomized `hash()` is used.
Epsilon exploration selects uniformly from both actions; greedy ties are
uniformly randomized. Epsilon zero does not execute the exploration branch.
Different reward-series identifiers also give separate action RNG streams.

Alpha is 0.1; gamma is 1; initial supported V and all Q values are zero.
`src/td.py`, `src/monte_carlo.py` and `src/q_learning.py` are reused without
changes. `ModelBased` gains a sparse convergence evaluator while its Part C
two-sweep method stays unchanged. Numerical Part C references are never used
in Part D. Environment handling, policies, persistence, experiment stages,
plotting and the independent audit are separate modules.

## Rewards, termination and incomplete games

Standard reward is +1 win, -1 loss, zero draw/nonterminal transition.
The additional Q series changes only a naturally terminated draw to +0.5.
Raw environment reward and learning reward are logged separately. Nonterminal
zero rewards and truncated/cutoff games never receive a draw bonus.
All fixed-policy and frozen-evaluation games use raw environment rewards;
draw-bonus utility is subsequently calculated for every evaluated policy.

Natural terminal successors are normalized to `END` before learning; raw next
observations remain in the logs. Environment truncation and the 100-action
safety cutoff are separate flags. An incomplete game is excluded from win,
loss, draw and complete-return metrics; MC never consumes it as a complete
episode. TD/Q bootstrap on a nonterminal cutoff successor; the empirical model
retains its observed nonterminal transition and reports missing support.
No hidden-state repair or fabricated terminal reward is used.

## Fixed-policy estimates and missing data

All three learners consume one pass over the same saved transition log, in
the same episode order. Checkpoints are written after complete episode
boundaries at the requested game counts; all previous learning is retained.
Each checkpoint records the shared input hash and parameters.

The empirical model compiles sparse adjacency once per checkpoint, then
performs synchronous fixed-policy evaluation with tolerance 1e-6 and at most
10,000 sweeps. Only the last table is retained. Evaluation covers observed
source states and observed nonterminal successors, rather than treating
unvisited display cells as known states. Missing policy pairs are unknown;
unknown successor values propagate back to their dependents. Residual,
iteration count, supported-subproblem convergence and full-domain convergence
are recorded separately. A stable set of unknown values is not convergence.

The long `values.csv` files distinguish `observed`, `missing`,
`unsupported_policy_pair` and `unsupported_successor`. Blank CSV values are
missing estimates; zero visit counts are actual observed counts of zero.
Unobserved model actions have blank probability/reward, not estimated zeros.
Plots mask missing estimates in gray, use a shared V scale of [-1,1], and
keep visits on a separate scale. Usable-ace and no-usable-ace views are separate.
For each fixed run, the three least-visited and three most-visited positive-count
states are chosen using final visit counts, with lexicographic observation
tie-breaking. Their trajectories at every checkpoint are in `selected_states.csv`.

## Frozen evaluation and metrics

Frozen action selection uses dictionary `get()` and never inserts unknown
states. Both unknown Q actions have initialized value zero, so an unseen state
uses a seeded uniform greedy tie. Unvisited actions/states are counted in
evaluation. Q values and training counters are fingerprinted before and after;
the independent verifier reconstructs the loaded fingerprint as well.

Metrics are per completed game:

```text
mean_raw_reward = (wins - losses) / completed_games
mean_draw_bonus_utility = (wins + 0.5 * draws - losses) / completed_games
```

Requested/completed/excluded games, separate truncations/cutoffs, all outcome
counts/rates and unknown-decision counts are saved per seed. Aggregate tables
show the mean, sample standard deviation, minimum and maximum over three seeds.
No statistical significance is claimed. Bonus utility is never compared to
another policy's raw reward as if they were the same objective.

## Storage and audit

```text
outputs/part-d/
  manifest.json
  fixed-policy/<policy>/seed-<seed>/
    transitions.jsonl.gz, episodes.csv, summary.json
    checkpoint-<games>/{values.csv,transition_model.csv,model_convergence.json,parameters.json}
  q-learning/<policy>/seed-<seed>/
    transitions.jsonl.gz, episodes.csv, q_values.csv, blocks.csv, summary.json
  evaluation/<policy>/seed-<evaluation-seed>/
    transitions.jsonl.gz, episodes.csv, summary.json
  tables/
  plots/                  # PNG, SVG and source-file index
  verification/
```

Gzip JSONL is UTF-8, one transition object per line, with complete-precision
JSON numbers. Gzip container timestamps are not used as reproducibility
evidence; compare decompressed content. CSV preserves full float precision.
Logs include experiment label, policy, seed, game/step, observation, action,
raw/learning rewards, raw/normalized successors and all completion flags.
Episode rows contain actions, outcome, both returns and completion flags.
Unvisited actions are explicitly flagged in long Q tables, including all greedy
ties. Wide policy tables use 0=Stick, 1=Hit, 2=Tie and blanks for unseen states.

Training curves use nonoverlapping 1,000-game blocks with separate raw reward,
learning reward and win/loss/draw rates; all seeds remain visible. Frozen plots
show separate seed points and the three-seed mean. The plot index records the
saved sources and SHA256 hashes for each figure; figures are produced without
retraining. Wide tables and plots are derived from the long saved estimates.

`src/part_d_verify.py` independently rereads every saved transition. It does not
import or call any learning class. It checks run/game/step order, continuity,
action decisions including seeded exploration/ties, reward conversion,
terminal handling, episode outcomes, checkpoint prefixes, model probabilities
and mean rewards, MC suffix sums, scalar TD/Q updates, counts, frozen
fingerprints, block data and aggregate metrics. It also validates plot-source
hashes and protected source CSV/photo/Part C artifact hashes. Its numerical
tolerance is absolute 1e-12. Actual audit results are written only after checks
finish. Short repeated training runs test reproducibility without repeating
the full expensive experiment matrix.

See `SUBMISSION.md` for measured results, interpretations and relative links.
The original handwritten-evidence and chronology limitations still apply;
the complete homework is not declared ready for submission solely because
the simulation work is complete.
