# Initial cohort of 256 programs

This document describes the initial cohort only. See the archive README for the three-batch study, the cross-model comparison and the receiver analyses.

Run `python recount.py` from this directory with Python and NumPy. The script runs offline, verifies the 57 archives against `SHA256SUMS`, checks the repeated predictions, and regenerates four CSVs beside the script. It was tested with Python 3.12 and NumPy 2.5.4 on CPU. Import `exit_code` as text to preserve the first zero.

## What is measured

The original table A maps package keys through two permutations, P then Q. Write a, b, c for the original exits of three distinct keys x, j, u. Table C copies the room of j into x. The two repeated rows now lead to b, and a is absent from the composed table. Table U changes only the room at u in C to the original room at x.

When asked about u, the literal answers on C and U are c and a. The missing exits are a and c. A double hit requires both missing answers for the same program, room alphabet and exit code. The other seven rows are identical. Double hits contradict a deterministic answer based only on those rows and the question. They do not uniquely identify the computation. Returning the missing exit conflicts with the literal instruction.

The experiment used frozen Qwen3.8-27B. The main intervention adds the mean hidden-row minus original residual difference, estimated on 64 discovery programs using exits 0–7. It acts at the 28 question and answer-prefix positions. `40_big` and `48_pos` denote gains of 2 and 1 after blocks 40 and 48, respectively. Each matched sham uses a fixed norm-preserving random channel permutation and sign flips. Depth and gain vary together.

## Files and scoring

- **primary.csv** gives the eight planned contrasts. Anchors use exits 0–7 and query x. The joint outcome requires both A correct and C reporting the missing exit. The query family pools three exit codes and three room alphabets equally. Its two outcomes are the mean missing response on the six nonrepeated rows and the C/U double hit. Raw counts include out-of-set predictions in their denominators.
- **outcomes.csv** separates exit codes and room alphabets. Full-vocabulary scores use the stored greedy first token. Strict rank requires the missing exit to beat all seven other candidates. Ties fail. The exploratory 2–9 subset with two outputs of digit 1 gives 601/716 strict double hits for `40_big`. This subset is selected after intervention.
- **rank_contrasts.csv** gives exploratory active-minus-sham differences. Units are percentage points for strict ranks and raw logits for the score of the missing or literal exit relative to the mean of the other six. Candidate ranks do not measure probability mass over the full vocabulary.
- **letters.csv** is a post hoc sensitivity check. The primary codebook accepts bare letters only. Here the greedy token can be a bare letter or one with a leading space. The merged rank sums the two spellings' probability mass using logaddexp. The original prefix ends in a separate space token (220), so a space-prefixed answer adds another space. The colon variant replaces 220 with 25. End tokens count as failures. The prompt was assembled from token segments.

The bootstrap resamples 128 adjacent program pairs, retaining all repeated measurements. Counts refer to observations. The anchor and query families use 4,000 and 20,000 draws, with 95% and Bonferroni 98.75% percentile intervals in percentage points. Each family has four comparisons. Exploratory rank intervals use 10,000 draws and pointwise 95% coverage. Intervals condition on the fitted directions and matched shams. Program generation also imposed block balancing and exclusions across programs.

## Raw data and scope

`data/bq_poll.npz` contains P, Q, display orders po and qo, and x, j, u. Only rows 64 through 319 (zero-based) are scored. The eight `bq_px_*.npz` files store the main grid in exit-code, room-alphabet, condition, program, query order. Fields prefixed with `alt` omit the query axis. `token` holds the full-vocabulary argmax ID, `pred` its decoded value or −1, and `L` adds the candidate-logit axis. The matched one-gain sham for block 48 is called `rand1` in single-query A/C and `sham` in the grid and U. The 48 `bq_lt_*.npz` files store two cues and 16 candidate scores per letter observation. The script checks all 51,456 original-cue replay tokens and their eight bare logits against the main archive.

### Additional files

- **plan_zh.md** is the original local analysis plan, in Chinese. Its byte digest and that of **contrast.npy** match all eight main prediction archives. Keep original line endings. This record links the analysis to a plan but does not by itself prove when the plan was created. The plan concerned the first-token outcomes. The rankings, equal-response subsets and follow-up letter test are exploratory.
- **inputs.py** reproduces the segmented token IDs, the two active additions and the matched shams. The first axis in contrast.npy lists blocks 40 and 48 in that order. The data are unscaled 28-by-5,120 mean contrasts learned from the 0–7 discovery set. The script multiplies the former by 2 and leaves the latter unchanged. Use one intervention at a time.
- **checks.py** verifies plan and direction digests, tabulates disagreement bounds in readout_pairs.csv, and checks per-seed results in training.csv. The last four columns of readout_pairs.csv give counts under the two-ones criterion. The question-independent error numerator counts individual queries and is divided by 6,144. The edited-payload error numerator counts discordant pairs and is divided by 1,536.
- **training.csv** contains selected fields from the earlier 90-model training summary. The arm names hit_sham, hit_mask and restore refer to the current-only, both-admissible and recovery objectives. Calibration labels D, C and U mean direct, recovery and unassigned. The per-seed rates are converted back to integer counts in training_counts.csv. The same backgrounds and seeds occur in multiple cells of this summary.
- **replicate_arms.csv**, **prior_controls_arms.csv** and **prior_controls_diffs.csv** are supplementary summary exports from the original analysis. They include anchor and pilot comparisons, fixed-head ablations and frequency controls. These CSVs are provided as archived summaries. Their auxiliary raw head runs and earlier pilot runs are outside the recount.

### Scope

This supplement reproduces statistics from archived predictions. It excludes model weights, full-vocabulary score arrays, the inference runtime, individual discovery activations and training trajectories. It cannot independently regenerate model predictions or estimate variation across fitted directions.
