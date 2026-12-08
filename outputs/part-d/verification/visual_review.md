# Figure review

All 42 full-experiment PNG figures were opened as seven six-image contact
sheets (`plot-review-1.png` through `plot-review-7.png` in this directory).
The following representative source figures were also opened at full resolution:

- `fixed-values-hit_below_20-seed11-ace0.png`
- `fixed-values-hit_below_17-seed22-ace1.png`
- `q-policy-q_standard_eps0.2-seed11.png`
- `training-q_draw_bonus_eps0.2.png`
- `evaluation-rewards.png`
- `evaluation-outcomes.png`

Titles, axes, legends, color scales and missing-value masking were checked.
The source PNGs have readable labels without observed clipping or overlapping
legends. Missing V/policy cells are gray; visit counts of zero use the count
scale. Both ace rows of each final Q plot use a shared visit scale. V and Q
margin scales are consistent across their comparison panels. Training and
frozen evaluation are explicitly labeled and shown separately. Individual
seed results remain visible, without smoothing the 1,000-game block curves.

The initial smoke attempt exposed a matplotlib colorbar API call error; it
was fixed before full experiments. All final figures were rebuilt successfully
from saved results. No simulations were repeated for the final shared-scale
plot adjustment. The full numerical audit passed before the display-only
rebuild, and all final plot-source hashes were checked again afterward.

Each PNG has a corresponding SVG. Source paths/hashes are recorded in
`../plots/index.json`; dimensions and nonblank-image checks are recorded in
`plot_data_integrity.json`. This visual review complements the independent
verification of all 336 wide tables; it does not replace numerical checks.
