# Part C verification record

- Python: 3.13.12; pytest: 9.1.1.
- Commands completed successfully: `python -m src.paper_replay`; `python -m pytest -q`.
- Test result: 19 passed.
- Numeric reference-versus-program comparisons: 301.
- Mismatches at absolute tolerance 1e-12: 0.
- Maximum absolute difference: 2.7755575615628914e-17.
- Numeric checks by method: model-based 53, MC 18, TD 90, Q-learning 140.

The current request's model, sweep, MC, TD/Q update, final value, greedy-action
and Q-visit tables were also checked directly against exported results,
independently of the program's reference module. All checked entries agree.
All 16 TD and 16 Q updates include old value, reward, successor value, target
and new value. No learning algorithm or numerical reference was changed.

Photograph review is partial, not a claim of 301 verified handwritten entries.
See [the review and corrections](../../paper/photo-review.md) for missing pages,
ambiguous signs and corrected wording. All six saved JPEG copies match the
committed originals byte for byte; the two duplicate pairs are retained.
The report's provenance wording and maximum-difference summary were updated.
Before publication, CSV/transcript line endings were standardized to LF to
avoid doubled carriage returns on Windows; a regression assertion checks this.
No numerical reference or learning algorithm changed.

Source CSV and README integrity are checked against Git HEAD separately.
No Part D work, staging, commits or pushes were performed in this verification.
