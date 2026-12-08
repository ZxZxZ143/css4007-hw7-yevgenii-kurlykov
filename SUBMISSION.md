# HW7 submission — Blackjack

## AI-use declaration

ChatGPT assisted with calculations, explanations and preparation of reference
answers. Codex assisted with the comparison table, Python implementation,
testing, photograph review, verification and documentation. For Part D, Codex
implemented the experiment runner, ran required and additional simulations,
independently reconstructed results from logs, and prepared tables and plots.
The original
handwriting is preserved; typed corrections and reference-based additions are
identified separately below. Program comparisons use independent reference
values, not a claim that every reference entry is visible in the photographs.

## Setup and reproduction

Part C uses Python 3.13.12 and pytest 9.1.1. Runtime code uses only the standard
library. From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m src.paper_replay
python -m pytest -q
```

See [Part C documentation](PART_C.md) for architecture, report descriptions and
validation. Part D has separate dependencies and reproduction instructions in
[PART_D.md](PART_D.md); the Part C runtime still uses only the standard library.

## Part A — Count states and actions

Original photographs: [01, Blackjack and Durak](paper/part-a/01-part-a-blackjack-durak.jpg)
and [02, identical duplicate](paper/part-a/02-part-a-blackjack-durak-duplicate.jpg).
The counts visible on these pages agree with the reference answers. Separate
[corrections and legibility notes](paper/photo-review.md) preserve the originals.
No photograph shows tic-tac-toe, Nim or the comparison table; those typed
answers below are reference-based additions. Written answers are filled, but
Part A's required handwritten evidence remains incomplete.

### Blackjack as an MDP

The observation is `(player sum, dealer showing card, usable ace)`. Actions are
`0 = Stick` and `1 = Hit`. Rewards are +1 for a win, -1 for a loss, and zero for
a draw or a nonterminal transition. A game terminates when the player busts or
sticks and the dealer completes play. A usable ace currently counts as 11;
it can change to 1 after a draw, affecting the successor sum and bust risk.
The flag therefore affects transitions and must be included in the observation.

### A1. Blackjack

For player sums 12–21, dealer showing cards 1–10 and two usable-ace flags:

```text
Observation entries = 10 × 10 × 2 = 200
Action labels = 2; legal actions at a decision observation = 2
Q-table entries = 200 × 2 = 400
```

This is an exact count of entries in the restricted observation encoding,
not a count of full environment states. Sums below 12 and `END` are excluded.
The handwritten sentence saying they are included is corrected here; the
dealer factor means the showing card, not the dealer's full sum.
Hands `(10,8)` and `(9,9)`, each with dealer showing 6, both yield
`(18,6,False)`. The observation does not reveal the underlying cards. Giving
the learner the dealer's hidden card would leak information unavailable in play.

### A2. Durak

Use two-player, 36-card, non-transfer Durak. Unordered six-card hands:

```text
C(36,6) = 36! / (6! × 30!) = 1,947,792
Unknown cards after own six cards and one exposed trump: 36 - 6 - 1 = 29
Candidate opponent hands: C(29,6) = 29! / (6! × 23!) = 475,020
```

Order within a hand does not change the hand, so combinations are used. These
are state components, not the complete state space; even a pair of hands does
not specify the order of future stock draws. No exact reachable-state count
for the whole game is claimed.

With six distinct cards, an opening attack has **6** legal one-card actions.
Against 10♣ with hearts as trumps and hand `{6♣,9♣,A♣,7♥,Q♥,8♠}`, legal
defense actions are **A♣, 7♥, Q♥ or pick up: 4 actions**. The photo lists
the ranks without explicit suits; the suits are made explicit here.

A basic action encoding has 36 card labels, pick up and end attack: **38
labels**. Legality depends on phase and cards; explicit targeting of multiple
attacks may require additional information. An elementary action is one card
play or one permitted pick-up/end-attack decision, not a sequence of plays.

The full simulator state stores both hands, attack/defense pairs, trump
information, ordered stock, discarded cards, phase and current player.
The player observes their own hand, visible table, exposed trump information,
stock size, public discarded-card information, phase and current player.
The opponent's hand and stock order are hidden. The same visible table can
conceal different hands and future outcomes.

### A3. Tic-tac-toe

Each of nine cells is empty, X or O: **3⁹ = 19,683 board encodings**.
This exact encoding count is an upper bound for legally reachable boards:
some encodings violate alternating turns, or require play after a win.
There are **9 cell-placement action labels**.

```text
X O X
. O .
. . .
```

X and O each have two marks, so **X moves next**. With one-based `(row,column)`
indices, legal placements are `(2,1), (2,3), (3,1), (3,2), (3,3)`: **5 actions**.
In a legal nonterminal game, mark counts determine the turn. Multiplying
every board encoding by two is not an exact legal-state count. There is no
hidden information.

### A4. Nim

For three labeled piles initially containing `(2,3,4)`:

```text
Pile configurations = (2+1)(3+1)(4+1) = 3 × 4 × 5 = 60
Including two player-to-move labels = 60 × 2 = 120 encodings
```

This does not claim that every encoding is reachable from the specified
initial position and starting player. A move is `(pile, stones removed)`:

| Position | Legal actions | Count |
| --- | --- | ---: |
| `(2,3,4)` | `(1,1), (1,2), (2,1), (2,2), (2,3), (3,1), (3,2), (3,3), (3,4)` | 9 |
| `(0,1,2)` | `(2,1), (3,1), (3,2)` | 3 |
| `(0,0,0)` | None; terminal | 0 |

Choosing only a pile omits the removal amount. Taking the last stone wins.
Unlabeled piles would merge configurations differing only by pile permutation.
There is no hidden information.

### A5. Comparison

| Game        | Representation                     | State-count formula                    | Count type                   | Action representation            | Legal actions in example | Hidden information |
| ----------- | ---------------------------------- | -------------------------------------- | ---------------------------- | -------------------------------- | ------------------------ | ------------------ |
| Blackjack   | Sum, dealer card, usable ace       | 10 × 10 × 2 = 200                      | Restricted observation count | Hit / stick                      | 2                        | Yes                |
| Durak       | Own hand / candidate opponent hand | C(36,6) = 1,947,792; C(29,6) = 475,020 | State components             | Play card / pick up / end attack | 6 / 4                    | Yes                |
| Tic-tac-toe | 3×3 board                          | 3⁹ = 19,683                            | Upper bound for legal boards | Cell placement                   | 5                        | No                 |
| Nim         | Labeled piles and player           | 3 × 4 × 5 × 2 = 120                    | Encoding count               | Pile and removal amount          | 9 / 3 / 0                | No                 |

Durak would require an especially large Q-table because of the large number of card combinations, hidden information and possible actions. Tic-tac-toe also has more board encodings than the restricted Blackjack representation or small Nim game.

The number of action labels does not always equal the number of legal actions because available actions depend on the current state.

## Part B — Paper calculations

Original photographs:

- [03: model-based calculations](paper/part-b/03-part-b-model-based.jpg)
- [04: Monte Carlo and TD pass 1](paper/part-b/04-part-b-monte-carlo-td-pass-1.jpg)
- [05: TD pass 2 and Q-learning pass 1](paper/part-b/05-part-b-td-pass-2-q-pass-1.jpg)
- [06: identical duplicate of 05](paper/part-b/06-part-b-td-pass-2-q-pass-1-duplicate.jpg)

Legible results on these pages agree with the references. Some overwritten
signs, decimals and labels are ambiguous; see the separate
[photo review and corrections](paper/photo-review.md). Q-learning pass 2 and
the final Q-table are absent from the photographs. Their typed values below
are independently checked reference calculations, not photographed results.
Part B's written calculations are filled; original evidence is still incomplete.

Parameters: `gamma = 1`, `alpha = 0.1`, initial V/Q = 0, and terminal
continuation = 0. The fixed policy hits below 20 and otherwise sticks.
States are A=`(18,6,False)`, B=`(20,6,False)`, C=`(17,6,True)`,
D=`(17,6,False)` and E=`(21,6,False)`. `END` is not a decision state.

### B1. Model-based learning

```text
P(s'|s,a) = N(s,a,s') / N(s,a)
R(s,a,s') = sum of rewards for the triple / N(s,a,s')
V_next(s) = sum_s' P(s'|s,policy(s)) × [R(s,policy(s),s') + gamma × V_previous(s')]
```

| State | Action | Next | Count | Probability | Mean reward |
| --- | --- | --- | ---: | ---: | ---: |
| A | Hit | B | 2 | 2/3 | 0 |
| A | Hit | END | 1 | 1/3 | -1 |
| B | Stick | END | 2 | 1 | (1-1)/2 = 0 |
| C | Hit | D | 1 | 1 | 0 |
| D | Hit | E | 1 | 1 | 0 |
| E | Stick | END | 1 | 1 | 0 |

Pair counts are `(A,Hit)=3`, `(B,Stick)=2`, `(C,Hit)=1`, `(D,Hit)=1`,
`(E,Stick)=1`: **8 transitions**. Unobserved pairs are `(A,Stick)`,
`(B,Hit)`, `(C,Stick)`, `(D,Stick)` and `(E,Hit)`; their transition
probabilities and rewards are not estimated as zero.

| State | Sweep 1 substitution | Sweep 2 substitution |
| --- | --- | --- |
| A | `(2/3)(0+0) + (1/3)(-1+0) = -1/3` | `(2/3)(0+V1(B)) + (1/3)(-1+0) = -1/3` |
| B | `1(0+0) = 0` | `1(0+0) = 0` |
| C | `1(0+0) = 0` | `1(0+V1(D)) = 0` |
| D | `1(0+0) = 0` | `1(0+V1(E)) = 0` |
| E | `1(0+0) = 0` | `1(0+0) = 0` |

| State | V0 | V1 | V2 |
| --- | ---: | ---: | ---: |
| A | 0 | -1/3 | -1/3 |
| B | 0 | 0 | 0 |
| C | 0 | 0 | 0 |
| D | 0 | 0 | 0 |
| E | 0 | 0 | 0 |

Both sweeps read only the previous table and evaluate the fixed policy;
they do not maximize over actions. These empirical probabilities come from
limited experience and need not equal true game probabilities.

### B2. Every-visit Monte Carlo

```text
G_t = r_(t+1) + gamma × G_(t+1), with G after termination = 0
V(s) = sum of returns from all visits / visit count
```

| Game | Visit | Full return |
| --- | --- | ---: |
| 1 | A | 0 + 1 = 1 |
| 1 | B | 1 |
| 2 | A | -1 |
| 3 | C | 0 + 0 + 0 = 0 |
| 3 | D | 0 + 0 = 0 |
| 3 | E | 0 |
| 4 | A | 0 - 1 = -1 |
| 4 | B | -1 |

| State | Returns | Count | Value |
| --- | --- | ---: | ---: |
| A | 1, -1, -1 | 3 | (1-1-1)/3 = -1/3 |
| B | 1, -1 | 2 | (1-1)/2 = 0 |
| C | 0 | 1 | 0 |
| D | 0 | 1 | 0 |
| E | 0 | 1 | 0 |

All four games are processed once, counting every nonterminal visit.

### B3. TD(0)

```text
Target = reward + gamma × V(next state)
V_new = V_old + alpha × (Target - V_old)
```

Pass 1:

| Game | Transition | Old V | Reward | Successor V | Target | New V |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A → B | 0 | 0 | 0 | 0 | 0 |
| 1 | B → END | 0 | 1 | 0 | 1 | 0.1 |
| 2 | A → END | 0 | -1 | 0 | -1 | -0.1 |
| 3 | C → D | 0 | 0 | 0 | 0 | 0 |
| 3 | D → E | 0 | 0 | 0 | 0 | 0 |
| 3 | E → END | 0 | 0 | 0 | 0 | 0 |
| 4 | A → B | -0.1 | 0 | 0.1 | 0.1 | -0.08 |
| 4 | B → END | 0.1 | -1 | 0 | -1 | -0.01 |

Pass 2, retaining the pass-1 table:

| Game | Transition | Old V | Reward | Successor V | Target | New V |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A → B | -0.08 | 0 | -0.01 | -0.01 | -0.073 |
| 1 | B → END | -0.01 | 1 | 0 | 1 | 0.091 |
| 2 | A → END | -0.073 | -1 | 0 | -1 | -0.1657 |
| 3 | C → D | 0 | 0 | 0 | 0 | 0 |
| 3 | D → E | 0 | 0 | 0 | 0 | 0 |
| 3 | E → END | 0 | 0 | 0 | 0 | 0 |
| 4 | A → B | -0.1657 | 0 | 0.091 | 0.091 | -0.14003 |
| 4 | B → END | 0.091 | -1 | 0 | -1 | -0.0181 |

For example, the final A update is
`-0.1657 + 0.1 × (0.091 - (-0.1657)) = -0.14003`.
The pass-1 final B expansion must use
`0.1 + 0.1 × (-1 - 0.1) = -0.01`; its handwritten decimal is unclear.
Each transition is applied immediately, including terminal updates with zero
continuation. No reset occurs between games or passes.

| State | Initial V | Pass 1 | Pass 2 |
| --- | ---: | ---: | ---: |
| A | 0 | -0.08 | -0.14003 |
| B | 0 | -0.01 | -0.0181 |
| C | 0 | 0 | 0 |
| D | 0 | 0 | 0 |
| E | 0 | 0 | 0 |

### B4. Q-learning

```text
Target = reward + gamma × max_a Q(next state,a)
Q_new = Q_old + alpha × (Target - Q_old)
```

Start a fresh zero table, maximize over **both** action labels (including
unobserved actions), and retain it between games and passes.

Pass 1:

| Game | State | Action | Old Q | Reward | Max successor Q | Target | New Q |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A | Hit | 0 | 0 | 0 | 0 | 0 |
| 1 | B | Stick | 0 | 1 | 0 | 1 | 0.1 |
| 2 | A | Hit | 0 | -1 | 0 | -1 | -0.1 |
| 3 | C | Hit | 0 | 0 | 0 | 0 | 0 |
| 3 | D | Hit | 0 | 0 | 0 | 0 | 0 |
| 3 | E | Stick | 0 | 0 | 0 | 0 | 0 |
| 4 | A | Hit | -0.1 | 0 | 0.1 | 0.1 | -0.08 |
| 4 | B | Stick | 0.1 | -1 | 0 | -1 | -0.01 |

Pass 2 (not present in the photographs):

| Game | State | Action | Old Q | Reward | Max successor Q | Target | New Q |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A | Hit | -0.08 | 0 | 0 | 0 | -0.072 |
| 1 | B | Stick | -0.01 | 1 | 0 | 1 | 0.091 |
| 2 | A | Hit | -0.072 | -1 | 0 | -1 | -0.1648 |
| 3 | C | Hit | 0 | 0 | 0 | 0 | 0 |
| 3 | D | Hit | 0 | 0 | 0 | 0 | 0 |
| 3 | E | Stick | 0 | 0 | 0 | 0 | 0 |
| 4 | A | Hit | -0.1648 | 0 | 0.091 | 0.091 | -0.13922 |
| 4 | B | Stick | 0.091 | -1 | 0 | -1 | -0.0181 |

At the first pass-2 update, `max Q(B) = max(0,-0.01) = 0`, so
`Q(A,Hit) = -0.08 + 0.1 × (0 - (-0.08)) = -0.072`.
TD instead uses `V(B) = -0.01`, giving -0.073. The final Q update at A is
`-0.1648 + 0.1 × (0.091 - (-0.1648)) = -0.13922`.

| State | Pass 1 Q(Hit) | Pass 1 Q(Stick) | Pass 2 Q(Hit) | Pass 2 Q(Stick) | Greedy action after pass 2 |
| --- | ---: | ---: | ---: | ---: | --- |
| A | -0.08 | 0 (unobserved) | -0.13922 | 0 (unobserved) | Stick |
| B | 0 (unobserved) | -0.01 | 0 (unobserved) | -0.0181 | Hit |
| C | 0 | 0 (unobserved) | 0 | 0 (unobserved) | Tie |
| D | 0 | 0 (unobserved) | 0 | 0 (unobserved) | Tie |
| E | 0 (unobserved) | 0 | 0 (unobserved) | 0 | Tie |

| State | Hit visits after both passes | Stick visits after both passes |
| --- | ---: | ---: |
| A | 6 | 0 |
| B | 0 | 4 |
| C | 2 | 0 |
| D | 2 | 0 |
| E | 0 | 2 |

An untried action's initial zero does not establish that it is good. At A
and B, the reported greedy choice favors an unobserved action.

### B5. Final comparison

| State | Model-based V2 | Monte Carlo | TD(0) pass 2 | Q(Hit) | Q(Stick) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | -1/3 | -1/3 | -0.14003 | -0.13922 | 0 (unobserved) |
| B | 0 | 0 | -0.0181 | 0 (unobserved) | -0.0181 |
| C | 0 | 0 | 0 | 0 | 0 (unobserved) |
| D | 0 | 0 | 0 | 0 | 0 (unobserved) |
| E | 0 | 0 | 0 | 0 (unobserved) | 0 |

The methods use different update rules and amounts of processing on limited
experience. Model-based evaluation and MC aggregate samples; TD/Q are affected
by sequential updates and repeated passes. Q learns action values and maximizes,
while the others evaluate the supplied policy. Fixed-history replay verifies
updates, not action selection, exploration or improved policy performance.

## Part C — Reproduce the calculations

Reproduction command: `python -m src.paper_replay`. Tests: `python -m pytest -q`.
Actual environment: **Python 3.13.12, pytest 9.1.1**. Installation is shown in
Setup and reproduction. Runtime computation uses only the standard library.

The loader preserves the supplied CSV order and checks four games, eight
transitions, five states and complete terminal histories. Separate learners
implement model-based evaluation, every-visit MC, TD(0) and Q-learning; the
replay module handles loading, reporting and comparison. Tables retain values
between passes. Q considers both actions, and terminal continuation is zero.
No Gymnasium histories are generated. See [implementation details](PART_C.md).

| Method | Numerical comparisons | Mismatches at absolute tolerance 1e-12 |
| --- | ---: | ---: |
| Model-based | 53 | 0 |
| Monte Carlo | 18 | 0 |
| TD(0) | 90 | 0 |
| Q-learning | 140 | 0 |
| Total | **301** | **0** |

The **maximum absolute difference is `2.7755575615628914e-17`**.
All **19 tests passed**. The checks cover triple/pair counts, observation
status, probabilities, rewards, V0/V1/V2, MC returns/counts/averages, every
old/reward/successor/target/new field of all 16 TD and all 16 Q updates, both
pass tables and Q visit counts. Greedy actions/ties and unobserved pairs also
passed the existing tests. Dedicated cases test synchronous sweeps, repeated
MC visits, retained tables, untried Q actions and zero terminal continuation.

Full comparisons are in
[paper_vs_program.csv](outputs/paper-replay/paper_vs_program.csv), with columns
`method, state, action, sweep_or_pass, game, step, metric, paper_value,
program_value, difference, matches`. The signed difference is program minus
reference. Program values come from actual learner outputs; independently
specified reference checkpoints are not substituted into learners. These are
reference-versus-program comparisons, not 301 verified handwritten entries.
Partial photographic coverage and ambiguities are recorded in the
[photo review](paper/photo-review.md).

No algorithm defect was found. Differences below tolerance are floating-point
representation effects, such as TD A's `-0.14003000000000002` versus the
reference `-0.14003`; internal computation and CSV export are not rounded.
The handwritten wording/notation corrections in the photo review are separate
from program mismatches and remain visible alongside unchanged originals.

- [Full replay transcript and substitutions](outputs/paper-replay/replay.txt)
- [Transition model and unobserved actions](outputs/paper-replay/transition_model.csv)
- [Model-based sweeps](outputs/paper-replay/model_based_sweeps.csv)
- [Monte Carlo returns](outputs/paper-replay/monte_carlo_returns.csv) and [values](outputs/paper-replay/monte_carlo_values.csv)
- [TD updates](outputs/paper-replay/td_updates.csv) and [values](outputs/paper-replay/td_values.csv)
- [Q-learning updates](outputs/paper-replay/q_updates.csv) and [values](outputs/paper-replay/q_values.csv)
- [Final comparison](outputs/paper-replay/final_comparison.csv)
- [Verification record](outputs/paper-replay/verification.md)

### Evidence and remaining requirements

The six original JPEGs were committed in `b754f46` after local Part C
implementation had already begun. Committing the implementation later does
not establish compliance with the paper-before-implementation requirement.
No timestamps or history were altered.

| Part | Written documentation / implementation | Remaining original evidence |
| --- | --- | --- |
| A | All four games and comparison filled | Handwritten tic-tac-toe, Nim and comparison table; clarification of A1 wording |
| B | All four methods, intermediate tables and comparisons filled | Q-learning pass 2/final Q-table and clarification of ambiguous entries |
| C | Implemented and numerically verified | Complete handwritten coverage is still needed for a fully evidenced paper/program comparison |

The submission is not claimed fully complete because these original-evidence
and chronology limitations remain. The completed Part D experiments follow.

## Part D — Simulated games

### Fixed-policy value estimates

#### Experimental setup

Environment: `gym.make("Blackjack-v1", natural=False, sab=False)`. Actual
versions: Python **3.13.12**, Gymnasium **1.4.0**, NumPy **2.5.5**, matplotlib
**3.11.2**, pytest **9.1.1**. Direct dependencies are pinned in
[requirements.txt](requirements.txt); [requirements-lock.txt](requirements-lock.txt)
records the full installed set. From the repository root:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m src.part_d all --smoke
.venv/Scripts/python.exe -m src.part_d all
```

The last command runs collection, training, frozen evaluation, reports and
the independent audit. Separate stages are `fixed`, `train`, `evaluate`,
`report` and `verify`; `report` reads saved results without retraining.
Use `--output-dir PATH` for a separate reproduction. Smoke data remains in
`outputs/part-d-smoke/` and is excluded from all results below. See
[PART_D.md](PART_D.md) and the [manifest](outputs/part-d/manifest.json).

Gamma=1, alpha=0.1 for TD/Q, and initial V/Q=0. Actions are 0=Stick and 1=Hit.
All returned decision observations are retained, including sums below 12.
Training seeds are 11/22/33; evaluation seeds are 1011/1022/1033 respectively.
Each run uses its own environment, seeded only on the first reset. A separate
Python action RNG uses the first eight SHA256 bytes of `phase|policy|seed`
as an unsigned big-endian seed. Epsilon zero disables exploration while
retaining randomized greedy ties. No hidden environment state is read.

Natural terminal successors become `END`; raw next observations remain in
the logs. Truncations and the 100-action safety cutoff are separate from
win/loss/draw. Incomplete episodes are excluded from MC and completed-outcome
metrics; TD/Q bootstrap from nonterminal cutoff successors. In the actual
full runs there were **zero truncations, safety cutoffs or excluded games**.

| Stage | Runs | Games per run | Actual games |
| --- | ---: | ---: | ---: |
| Fixed-policy data: required Hit-below-20 and additional Hit-below-17 | 6 | 10,000 | 60,000 |
| Q training: standard/draw-bonus × epsilon 0.2/0 × three seeds | 12 | 50,000 | 600,000 |
| Frozen evaluation: six policies × three evaluation seeds | 18 | 10,000 | 180,000 |
| Total, excluding smoke | **36** | | **840,000** |

#### Required fixed policy: Hit-below-20

Model-based evaluation, every-visit MC and TD each consume one pass over
the same saved games in the same order. Checkpoints follow games 100, 1,000
and 10,000. The empirical model performs synchronous evaluation to tolerance
1e-6, capped at 10,000 sweeps; no action maximization is used. Sparse adjacency
is compiled once per checkpoint. Unobserved pairs and unsupported successors
remain unknown rather than being replaced with zeros.

| Policy | Checkpoint | Observed states across seeds | Model sweeps across seeds | Converged runs |
| --- | ---: | --- | --- | ---: |
| Required Hit-below-20 | 100 | 96 / 116 / 118 | 6 / 6 / 5 | 3/3 |
| Required Hit-below-20 | 1,000 | 243 / 245 / 247 | 12 / 10 / 11 | 3/3 |
| Required Hit-below-20 | 10,000 | 280 / 280 / 280 | 11 / 11 / 11 | 3/3 |
| Additional Hit-below-17 | 100 | 97 / 101 / 106 | 8 / 6 / 5 | 3/3 |
| Additional Hit-below-17 | 1,000 | 242 / 247 / 241 | 9 / 9 / 9 | 3/3 |
| Additional Hit-below-17 | 10,000 | 280 / 279 / 280 | 9 / 9 / 9 | 3/3 |

Entries are ordered by seed 11/22/33. All 18 checkpoint models converged on
their observed source/successor domain, with no unsupported policy pairs or
successor-affected values in that domain. The 360-cell display grid has explicit
missing entries: at 10,000 games, 80 per Hit-below-20 run and 80/81/80 for
Hit-below-17. These cells are not estimated as zero. See
[checkpoint residuals and coverage](outputs/part-d/tables/checkpoint_summary.csv),
[method differences at every checkpoint](outputs/part-d/tables/method_differences.csv),
[long estimates and model files](outputs/part-d/fixed-policy/) and
[wide value/visit tables](outputs/part-d/tables/fixed-policy/).

For each run, states are selected by final positive visit count: the three
most frequent and three rarest, with lexicographic tie-breaking. Complete
trajectories for all selected states and seeds are in
[selected_states.csv](outputs/part-d/tables/selected_states.csv). Examples from
seed 11 (display rounded; a dash means missing):

| Policy | State (sum, dealer, ace) | Category | Games | Visits | Model V | MC V | TD V |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hit-below-20 | (20,10,False) | Frequent | 100 | 6 | 0.33333 | 0.33333 | 0.17290 |
| Hit-below-20 | (20,10,False) | Frequent | 1,000 | 60 | 0.46667 | 0.46667 | 0.51110 |
| Hit-below-20 | (20,10,False) | Frequent | 10,000 | 606 | 0.41584 | 0.41584 | 0.43930 |
| Hit-below-20 | (4,6,False) | Rare | 100 | 0 | — | — | — |
| Hit-below-20 | (4,6,False) | Rare | 1,000 | 1 | -0.61993 | -1 | 0 |
| Hit-below-20 | (4,6,False) | Rare | 10,000 | 1 | -0.69283 | -1 | 0 |
| Hit-below-17 | (20,10,False) | Frequent | 100 | 0 | — | — | — |
| Hit-below-17 | (20,10,False) | Frequent | 1,000 | 38 | 0.42105 | 0.42105 | 0.45329 |
| Hit-below-17 | (20,10,False) | Frequent | 10,000 | 514 | 0.43385 | 0.43385 | 0.27907 |
| Hit-below-17 | (4,9,False) | Rare | 100 | 0 | — | — | — |
| Hit-below-17 | (4,9,False) | Rare | 1,000 | 1 | -0.73077 | -1 | -0.02710 |
| Hit-below-17 | (4,9,False) | Rare | 10,000 | 1 | -0.44212 | -1 | -0.02710 |

The frequent terminal Stick state has matching model/MC estimates; constant-step
TD retains sensitivity to recent outcomes. Rare-state MC/TD values can remain
unchanged because that state is not revisited, while the model estimate changes
as successor estimates improve. Numerical convergence of the empirical model
does not imply accurate estimation of rarely observed states.

### Q-learning and baseline evaluation

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | Required fixed 20 | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 22 | Required fixed 20 | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 33 | Required fixed 20 | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 11 | Required standard Q / 0.2 | 1011 | 4167 | 4899 | 934 | 0 | -0.0732 |
| 22 | Required standard Q / 0.2 | 1022 | 4241 | 4843 | 916 | 0 | -0.0602 |
| 33 | Required standard Q / 0.2 | 1033 | 4188 | 4898 | 914 | 0 | -0.0710 |
| 11 | Required standard Q / 0 | 1011 | 4115 | 4840 | 1045 | 0 | -0.0725 |
| 22 | Required standard Q / 0 | 1022 | 4139 | 4952 | 909 | 0 | -0.0813 |
| 33 | Required standard Q / 0 | 1033 | 4221 | 4874 | 905 | 0 | -0.0653 |
| 11 | Additional fixed 17 | 1011 | 4060 | 4828 | 1112 | 0 | -0.0768 |
| 22 | Additional fixed 17 | 1022 | 4078 | 4904 | 1018 | 0 | -0.0826 |
| 33 | Additional fixed 17 | 1033 | 4029 | 4955 | 1016 | 0 | -0.0926 |
| 11 | Additional bonus Q / 0.2 | 1011 | 4200 | 4872 | 928 | 0 | -0.0672 |
| 22 | Additional bonus Q / 0.2 | 1022 | 4254 | 4887 | 859 | 0 | -0.0633 |
| 33 | Additional bonus Q / 0.2 | 1033 | 4215 | 4899 | 886 | 0 | -0.0684 |
| 11 | Additional bonus Q / 0 | 1011 | 4152 | 4861 | 987 | 0 | -0.0709 |
| 22 | Additional bonus Q / 0 | 1022 | 4223 | 4816 | 961 | 0 | -0.0593 |
| 33 | Additional bonus Q / 0 | 1033 | 4169 | 4951 | 880 | 0 | -0.0782 |

#### Required Q-learning: standard reward

Each epsilon/seed combination starts a fresh zero table and trains for 50,000
games. Exploration is uniform over two actions; greedy ties are randomized.
All evaluation tables are frozen: no exploratory branch, updates or dictionary
insertions. Q values and training counters have identical before/after
fingerprints. Across all 12 learned-policy evaluation runs there were zero
decisions in unseen states or with unvisited actions; training tables still
explicitly retain flags for actions not sampled during training.

At epsilon 0.2, every run visited 560 state-action pairs across 280 observed
states. Standard epsilon-zero runs visited 538/546/540 pairs, leaving
22/14/20 actions unvisited in observed states. Initial ties and changing signs
still produce some exploration at epsilon zero, but coverage is less complete.
Every unvisited zero is initialization, not evidence of a good action.

Mean frozen raw reward improved relative to fixed 20 for every standard-Q
seed. Across seeds, epsilon 0.2 averaged **-0.06813**, versus **-0.07303** for
epsilon zero and **-0.35307** for the required baseline. Epsilon 0.2 was better
on average, but not on seeds 11 and 33 individually. All means remain negative;
these finite runs do not establish optimality or statistical significance.

#### Additional fixed policy: Hit-below-17

This policy sticks at 17 or above regardless of usable ace. It used the same
three methods, checkpoints, 10,000-game data size and standard rewards as the
required fixed policy. Its separate frozen-evaluation mean raw reward was
**-0.08400**, improving over fixed 20 on all three seeds. The mean win rate
rose from **29.49% to 40.56%** and draws from **5.71% to 10.49%**. Sticking
earlier avoids many risky draws, although this threshold is not claimed optimal.

#### Additional Q-learning: draw reward +0.5

Only naturally terminated draws receive +0.5; wins/losses remain +1/-1 and
nonterminal Hit remains zero. Raw and transformed rewards are logged separately.
Training reward curves therefore optimize a different objective. Frozen
evaluation reports both metrics for every policy:

```text
raw mean = (wins - losses) / completed games
bonus utility = (wins + 0.5 × draws - losses) / completed games
```

| Policy | Raw reward, mean ± sample SD | Bonus utility, mean ± sample SD | Win rate | Loss rate | Draw rate |
| --- | --- | --- | ---: | ---: | ---: |
| Required fixed 20 | -0.35307 ± 0.00266 | -0.32450 ± 0.00295 | 29.49% | 64.80% | 5.71% |
| Additional fixed 17 | -0.08400 ± 0.00799 | -0.03157 ± 0.01030 | 40.56% | 48.96% | 10.49% |
| Required standard Q, epsilon 0.2 | -0.06813 ± 0.00696 | -0.02207 ± 0.00667 | 41.99% | 48.80% | 9.21% |
| Required standard Q, epsilon 0 | -0.07303 ± 0.00801 | -0.02538 ± 0.00906 | 41.58% | 48.89% | 9.53% |
| Additional bonus Q, epsilon 0.2 | -0.06630 ± 0.00267 | -0.02175 ± 0.00205 | 42.23% | 48.86% | 8.91% |
| Additional bonus Q, epsilon 0 | -0.06947 ± 0.00953 | -0.02233 ± 0.01150 | 41.81% | 48.76% | 9.43% |

Across seeds, the bonus improved raw reward by **0.00183** at epsilon 0.2 and
**0.00357** at epsilon zero; bonus utility improved by **0.00032** and
**0.00305**, respectively. Win rates rose by approximately 0.24 and 0.23
percentage points, while draw rates fell by 0.30 and 0.10 points. The observed
policy therefore did not simply produce more draws. Greedy action sets changed
in 49/32/33 of 280 jointly visited states at epsilon 0.2, and 32/30/35 at
epsilon zero, relative to the standard series.

The bonus was worse than its standard counterpart on seed 22 at epsilon 0.2
and seed 33 at epsilon zero under both reward metrics. The small mean gains
are not consistent per-seed improvements. Reward schemes also use separate
action RNG streams, and policies consume environment randomness differently;
these comparisons do not isolate a precise causal reward effect or establish
statistical significance. See [all evaluation metrics](outputs/part-d/tables/evaluation.csv),
[mean/SD/range](outputs/part-d/tables/evaluation_aggregate.csv) and
[policy changes](outputs/part-d/tables/policy_changes.csv).

### Plots and learned policies

All **42 figures** are saved as PNG and SVG, with source paths and hashes in
the [plot index](outputs/part-d/plots/index.json). Missing V/policy cells are gray,
not zero-colored; comparable V plots use [-1,1] and Q margins use [-2,2].
Training uses unsmoothed, nonoverlapping 1,000-game blocks. Individual seeds
remain visible in both training and frozen-evaluation plots.

- Fixed 20, seed 11: [no usable ace](outputs/part-d/plots/fixed-values-hit_below_20-seed11-ace0.png), [usable ace](outputs/part-d/plots/fixed-values-hit_below_20-seed11-ace1.png), [visits](outputs/part-d/plots/fixed-visits-hit_below_20-seed11-ace0.png).
- Fixed 17, seed 11: [no usable ace](outputs/part-d/plots/fixed-values-hit_below_17-seed11-ace0.png), [usable ace](outputs/part-d/plots/fixed-values-hit_below_17-seed11-ace1.png).
- Standard training: [epsilon 0.2](outputs/part-d/plots/training-q_standard_eps0.2.png), [epsilon zero](outputs/part-d/plots/training-q_standard_eps0.png).
- Bonus training, raw and learning reward separately: [epsilon 0.2](outputs/part-d/plots/training-q_draw_bonus_eps0.2.png), [epsilon zero](outputs/part-d/plots/training-q_draw_bonus_eps0.png).
- Final policy examples, both ace panels: [standard Q](outputs/part-d/plots/q-policy-q_standard_eps0.2-seed11.png), [bonus Q](outputs/part-d/plots/q-policy-q_draw_bonus_eps0.2-seed11.png).
- Frozen evaluation: [raw reward and common bonus utility](outputs/part-d/plots/evaluation-rewards.png), [win/loss/draw rates](outputs/part-d/plots/evaluation-outcomes.png).
- [All Q values, counts, status flags, logs and block curves](outputs/part-d/q-learning/), [wide policy/Q/visit tables](outputs/part-d/tables/q-learning/), [frozen logs](outputs/part-d/evaluation/).

All seeds, ace panels and checkpoints are available through the plot index
and result directories; the example links above do not replace those results.
Wide policy cells are 0=Stick, 1=Hit, 2=Tie, with blanks for unseen states.
Full float precision is retained in source CSV/JSON; displayed numbers are rounded.

### Explain your results

The model learns transition probabilities and mean rewards, then evaluates a
fixed policy. MC learns V from complete returns; TD learns V from one-step
bootstrapped targets. Q-learning learns Q and controls action choice through
maximization. Zero continuation at natural terminals prevents bootstrapping
from a nonplayable final observation. The usable-ace flag changes successor
sums and bust risk; separate panels show different learned action patterns.

Exploration improves action coverage, while sparse observations leave uncertain
estimates and seed-dependent policies. Constant alpha keeps TD/Q sensitive to
recent samples. Standard Q clearly improved the required weak baseline on
these seeds; its advantage over fixed 17 was much smaller. Bonus training
changed policies and the objective but did not consistently improve individual
seeds or increase draws. No finite-sample result is presented as an optimal
policy or a guarantee of future gains.

### Independent verification and remaining limitations

The independent audit reread **1,327,789 transitions** across all **840,000
games**. It reconstructed model counts/probabilities/rewards and checkpoint
solutions, every MC return, scalar TD/Q updates, seeded action choices,
training counters, frozen fingerprints, episode/block/aggregate metrics and
all **336 wide tables**. All checks passed at absolute tolerance 1e-12.
Plot-source hashes were checked for all 42 figures. The complete smoke flow
and short repeated-seed reproducibility tests also passed.

All **36 tests passed**. Part C replay was rerun into a temporary directory:
301 comparisons, zero mismatches, maximum difference
`2.7755575615628914e-17`; all ten numerical CSV reports matched the saved
Part C results. Original CSVs, photos and Part C artifacts were preserved.

Evidence: [full audit](outputs/part-d/verification/audit.json),
[Part C regression](outputs/part-d/verification/part_c_regression.json),
[manifest and protected hashes](outputs/part-d/manifest.json),
[visual figure review](outputs/part-d/verification/visual_review.md),
[short reproducibility check](outputs/part-d/verification/reproducibility.json)
and [tests/integrity](outputs/part-d/verification/tests_and_integrity.json).
Compressed UTF-8 JSONL retains every transition, and episode CSVs retain all
outcomes. No training run or unsuccessful comparison was dropped.

Parts A–C's missing handwritten pages and implementation-chronology limitation
remain as documented above. Completion of Part D does not make the entire
homework fully evidenced or ready for submission. The experiment and verification
stage left all changes local; publication is a separate subsequent step.
