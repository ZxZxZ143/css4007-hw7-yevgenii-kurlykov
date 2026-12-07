# HW7 submission — Blackjack

## AI-use declaration

Which tools did you use, and for what?

## Setup and reproduction

Record dependency versions, installation steps and exact commands for the
paper replay, training and frozen-policy evaluation.

## Part A — Count states and actions

Link your paper answers and comparison table for Blackjack, Durak, tic-tac-toe
and Nim. Show formulas, assumptions, example legal actions and hidden information.

| Game        | Representation                     | State-count formula                    | Count type                   | Action representation            | Legal actions in example | Hidden information |
| ----------- | ---------------------------------- | -------------------------------------- | ---------------------------- | -------------------------------- | ------------------------ | ------------------ |
| Blackjack   | Sum, dealer card, usable ace       | 10 × 10 × 2 = 200                      | Restricted observation count | Hit / stick                      | 2                        | Yes                |
| Durak       | Own hand / candidate opponent hand | C(36,6) = 1,947,792; C(29,6) = 475,020 | State components             | Play card / pick up / end attack | 6 / 4                    | Yes                |
| Tic-tac-toe | 3×3 board                          | 3⁹ = 19,683                            | Upper bound for legal boards | Cell placement                   | 5                        | No                 |
| Nim         | Labeled piles and player           | 3 × 4 × 5 × 2 = 120                    | Encoding count               | Pile and removal amount          | 9 / 3 / 0                | No                 |

Durak would require an especially large Q-table because of the large number of card combinations, hidden information and possible actions. Tic-tac-toe also has more board encodings than the restricted Blackjack representation or small Nim game.

The number of action labels does not always equal the number of legal actions because available actions depend on the current state.

Part A is not complete: photos/scans of the original handwritten answers are still pending. Commit the original handwritten calculations before implementing any learning algorithms.

## Part B — Paper calculations

Link scans/photos of all four methods. Commit the original paper work before
implementing learners. Keep originals alongside any corrections.

## Part C — Reproduce the calculations

Link the fixed-history replay output in outputs/paper-replay/.

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |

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
