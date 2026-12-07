# HW7 submission — Blackjack

## AI-use declaration

ChatGPT assisted with calculations, explanations and preparation of reference
answers. Codex assisted with the comparison table, Python implementation,
testing, photograph review, verification and documentation. The original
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
validation. Part D training and frozen-policy evaluation have not been run.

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

The submission is not claimed fully complete. Part D has not been started.

## Part D — Simulated games

### Fixed-policy value estimates

Link the shared logs, checkpoint value tables and visit counts. Explain
missing states and differences among model-based, Monte Carlo and TD estimates.

### Q-learning and baseline evaluation

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |

### Plots and learned policies

Link training curves, Q-tables, hit/stick policy tables and state-action counts.
Separate usable-ace and no-usable-ace results.

### Explain your results

Address prediction versus control, terminal updates, usable aces, exploration,
coverage, variation across seeds and whether the learned policy improved.
