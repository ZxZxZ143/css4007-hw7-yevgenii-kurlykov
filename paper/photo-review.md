# Original photograph review

All six uploaded JPEGs are preserved byte for byte. The files below are copies
of the committed files in `handwritten/originals/`; those originals are retained.
SHA256 checks confirmed identical source and destination bytes. There are four
unique images: 02 duplicates 01, and 06 duplicates 05. No image was cropped,
rotated, retouched or rewritten.

## Inventory and coverage

| Photograph | Visible work | Review result |
| --- | --- | --- |
| [01](part-a/01-part-a-blackjack-durak.jpg) | A1 Blackjack and A2 Durak | Counts 200, 2, 400, 1,947,792, 475,020, 6 and 4 agree with the references. See wording corrections below. |
| [02](part-a/02-part-a-blackjack-durak-duplicate.jpg) | Duplicate of 01 | Same SHA256; adds no coverage. |
| [03](part-b/03-part-b-model-based.jpg) | B1 model, both sweeps and V0/V1/V2 table | Legible triple counts, probabilities, mean rewards and sweep values agree. B's overwritten reward expression ends in zero. |
| [04](part-b/04-part-b-monte-carlo-td-pass-1.jpg) | B2 MC returns/means and B3 TD pass 1 | MC entries and legible TD entries agree. Some overwritten signs and arithmetic notation need qualification below. |
| [05](part-b/05-part-b-td-pass-2-q-pass-1.jpg) | B3 TD pass 2/final values and B4 Q-learning pass 1 | Legible values agree, including TD A=-0.14003 and B=-0.0181. Some right-edge expressions and a transition label are ambiguous. |
| [06](part-b/06-part-b-td-pass-2-q-pass-1-duplicate.jpg) | Duplicate of 05 | Same SHA256; adds no coverage. |

Unique SHA256 values:

```text
01/02 33900c05e13f8db0882afec95dbb7b82708059af12c9d70f97584ccc4f8ee3c0
03    3f2900b7d476e844f7dba5d901060cfa55f263cbc2f61b1255de57fe17efc28c
04    b1d2d67f28f2c7dd41d3e1e08b4786c317ccc8049b8e4b86573ffc550e802d0e
05/06 435441438288e1c7698724fbd17d81263a0d3d28206afdc2c0632792f93b4751
```

No uploaded photograph contains A3 tic-tac-toe, A4 Nim, the A5 comparison
table, Q-learning pass 2, or its final Q-table. The typed answers for those
items are reference-based calculations, not transcriptions of photographed
work. In particular, agreement of the complete reference-versus-program CSV
does not establish complete handwritten evidence.

## Corrections and ambiguous handwriting

Originals remain unchanged. These notes provide separate corrections and
clarifications; they do not silently replace handwriting.

| Location | Observation | Correct statement or calculation |
| --- | --- | --- |
| 01/02, A1 explanation below the Q-table count | The sentence says the representation includes player sums below 12 and the terminal marker. This is a wording error. | The restricted 200-entry observation representation **excludes** player sums below 12 and `END`. |
| 01/02, labels below `10 × 10 × 2` | The second factor is described as the dealer's sum. | It denotes the **dealer's showing card**, 1–10, not the dealer's full sum. The product 200 is correct. |
| 01/02, A2 defense list | Card ranks A, 7 and Q are shown without explicit suits. | The legal cards are A♣, 7♥ and Q♥; pick up gives the fourth action. |
| 01/02, A2 simulator description | Words at the right edge are cut off. | Do not infer the missing text. The complete typed simulator/observation definitions in `SUBMISSION.md` use the stated rules. |
| 04, TD pass 1, game 2 | The reward/sign region is overwritten; not every individual sign is reliable. | Target = -1; `0 + 0.1 × (-1 - 0) = -0.1`. The later A old value -0.1 and final table are consistent with this result. |
| 04 and 05/06, pass-1 final B update | The subtraction in the compact handwritten expansion looks like `-1 - 1`; the decimal before the second 1 is unclear. The result is shown as -0.01. | For both TD and Q, the old value is 0.1: `0.1 + 0.1 × (-1 - 0.1) = -0.01`. If read literally as `-1 - 1`, the written expansion would be incorrect. |
| 05/06, TD pass 2, game 1, second transition | The state letter before `→ END` is ambiguous and can look like A. | The supplied history requires **B → END**. Its old value -0.01, reward +1 and new value 0.091 identify this as the B update. |
| 05/06, narrow new-value column | Several full arithmetic expressions near the right edge are too cramped to transcribe with confidence. | Use the legible component columns and final TD table where available. The complete typed substitutions are independently checked reference calculations, not claimed as exact transcriptions of every stroke. |

No confidently legible final numerical result contradicts the references.
Ambiguous expressions are not counted as verified handwritten entries.
Missing pages and ambiguous entries remain distinct from numerical program
mismatches. Part A and Part B written documentation is filled, but the original
handwritten evidence is incomplete.

## Chronology

The original JPEGs were committed in `b754f46` after local implementation of
Part C had already begun. Committing the learning implementation later does
not establish that the photos preceded implementation. No timestamps or
history have been altered. This review does not claim the assignment's
paper-before-implementation requirement was satisfied.
