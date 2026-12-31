# Three-cycle renaming and question-suffix interventions

Run the offline checks from this directory with Python and NumPy.

    python -B reproduce.py

The command requires no model, tokenizer, accelerator or network access. We tested Python 3.12 with NumPy 2.5.4. The program writes `results/` and compares each numeric output with the corresponding table in `expected/` to an absolute tolerance of 1e-8. Run without Python optimization, since the inference and analysis scripts use assertions.

## What the analysis checks

- `manifest.json` lists SHA-256 digests of the archived inputs and analysis scripts. `data/complete.json` records the model, software versions, attention pattern, original source digests and all nine output digests. The machine and timing fields have been removed. The portable launcher has a separate digest.
- `audit3.py` reconstructs the edits and 197-token input sequences from the programs, including all 36,864 unpatched inputs. It verifies that each joint renaming preserves the composed map at all eight queries. Each block has one replay per recipient, shared across the three scopes. The 18,432 identity replays must agree exactly with the full forward pass on the winning token and all saved candidate scores.
- `reference/causal/` contains the overlapping outputs of the earlier single-position experiment. It retains the unpatched outputs and blocks 50–53 for all five intact-table arms and two copied-table arms. This provides independent values for 80,640 top-token IDs and 645,120 legal candidate logits. These repeats do not increase the sample size. When the sibling `paired/` directory is present, the script also checks the shared programs, intact and rewritten winners, and all five intact-table patch arms against the cross-model archive.
- `analyse.py` and `paired.py` compute estimates, intervals and paired transitions. `reproduce.py` verifies these counts against the independent positive-by-negative direction contingency tables in `results/audit.json`. A row and a column represent one program and rendering under the two cycle directions. The four categories are the original exit, the donor-room prediction, the donor-rule prediction and any other token.

## Trial structure and outputs

The archive contains 768 eight-row programs from the same test batches as the cross-model comparison. The batch identifiers 0, 1 and 2 correspond to seeds 931271, 931283 and 931291. The renderings are digits, Chinese numerals and Greek letters. The primary endpoint is the winning token across the full vocabulary. Only the exact bare digit counts as a hit.

Each `data/patch/q27_*.npz` retains the original measured arrays. The patch dimensions are completed block, scope, arm and program. The base arrays omit block and scope. The score arrays add a final dimension of 16 with eight bare logits followed by eight absent space-prefixed forms encoded as negative infinity. All three scopes use a fixed recipient prefix. The final question and answer prefix occupies 28 positions. The scopes are the final position (`last`), the preceding 27 positions (`rest`) and all 28 (`all`).

In the intact recipient, the three exits for packages x, j and u are a, b and c. Joint renaming in the positive direction (`plus`) predicts b under the donor-room account and c under the donor-rule account. The inverse (`minus`) reverses those predictions. The suffix O marks a matched edit of six cells using a fourth package in place of x. P and Q mark edits to only that table. The matched controls are scored on the corresponding active targets. The transpose arms comprise replay A, a P-only swap, a joint rewrite, an edit to the queried Q cell and an unrelated change in P. The extra swapO arm jointly renames two unrelated rooms. For the separate C and U arms the question is about package u.

- `outcomes.csv` contains 432 rows including program batches, individual renderings, shared-correct subsets, full-vocabulary winners and strict legal winners. A tie fails the strict criterion. Invalid reflects an out-of-set winner for token scoring or no unique legal winner for strict scoring. Change indicators always compare full-vocabulary winners. Rates are percentages. Contrasts are in percentage points, except for logit columns. D subtracts the matched rule gain from the matched room gain. G compares joint transposition with the unrelated P edit, and H compares the P-only transposition with that edit.
- `estimates.csv` contains 1,760 level and paired contrast estimates with pointwise percentile intervals. The bootstrap uses 10,000 draws with seed 20261230, resampling 32 groups of eight consecutive programs per batch. Both directions, renderings, arms, scopes and blocks remain paired. Blocks 50–53 are fixed. This analysis conditions on the earlier choice of sites and makes no correction for simultaneous comparisons. The scope contrast is all minus last, the block contrast is 52 minus 51, and their interaction is the difference of the scope contrasts across these blocks.
- `paired.csv` contains 48 exploratory transition summaries. Counts refer to individual direction trials for cycles and program-rendering pairs for transpositions. The scope interaction compares the full effect with the sum of the separate final and preceding-position effects. The logit differences and response transitions are secondary diagnostics.

## Optional inference in a separate environment

The files `run3.py`, `engine.py`, `inputs_phase.py`, `precheck.py`, `design.py`, `inputs.json` and `weights.json` match the original run digests. The program design and token checks are documented here. For new inference, copy those seven files and `go.sh` into a fresh working directory. Prepare a compatible Linux GPU environment with the versions in `data/complete.json`. The experiment uses BF16, batch size 64 and full sequence replay on one 96 GB GPU. Place a locally obtained Qwen/Qwen3.8-27B snapshot at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` under `model_q27/`. The file list and checksums are in `weights.json`. No model weights are included.

    bash go.sh

The portable launcher uses the active environment and checks local input digests before inference. It writes fresh files under `work/` and `patch/` with run metadata in the working directory. The first 64 digit programs compare replay to a full forward pass with a nonzero intervention for all twelve block and scope combinations. For a new run, execute `python -B audit3.py PATH_TO_NEW_RUN` from this directory. It reports differences from the earlier records. Exact agreement can depend on the software stack and numerical kernels. The default offline command always uses the archived predictions.
