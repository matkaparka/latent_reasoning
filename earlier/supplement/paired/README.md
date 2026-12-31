# Recounting the paired experiments

Run the following command in this folder with Python 3.10+ and NumPy. Tested with Python 3.12 and NumPy 2.5.4 on CPU.

    python -B reproduce.py

No network, model weights or accelerators are used. The command prints percentages, percentage-point contrasts and raw counts. It creates a local results directory with CSV files. Rates in CSV files are proportions.

## Analysis

- cross_model.py reselects a nonterminal block on two batches and evaluates the remaining one. It rotates all three folds. The objective is the frequency of the alternative exit after the rewrite minus its frequency after the unrelated edit. Ties select the earlier block. The paired bootstrap repeats selection and scoring in 10,000 draws with common weights across models, conditions and alphabets. Each batch contains 32 groups of eight consecutive programs. The output cross_model.csv includes pooled, per-fold and per-alphabet results and between-model contrasts.
- raw_counts.csv counts top-token outcomes at each selected block and its successor. The Q-only edit has its own target, the original exit plus one modulo eight. The changed column counts every rewrite that differs from replay.
- receiver files report third-hop accuracy and paired contrasts. Peer states come from adjacent program indices paired by XOR with 1. The key_bias file gives counts, rates and intervals for the cell follow-up. The equal_key file gives the unweighted mean of eight key-specific strict rates. Fixed addresses are evaluated directly on the original table and both edits. Receiver and cell analyses preserve program groups and use separate bootstrap streams.
- fixed.csv reports the later 768-program cohort for fixed steering at blocks 40 and 48. Paired hits require the two different missing exits on C and U. The rank criterion demands a unique maximum among the eight bare candidate logits.

## Archived inputs

The files retain only the fields needed for these analyses. Each batch contains the same 256 held-out programs across all models and renderings. Letters q4, l8 and q27 refer to Qwen3-4B, Llama-3.1-8B-Instruct and Qwen3.8-27B. Renderings are digits, Chinese numerals and Greek letters, in that order. The three seed identifiers are 931271, 931283 and 931291.

- programs.npz contains permutations P, Q and S, the display order of S and indices x, j and u. All logical indices are zero-based.
- In each model file, patch contains full-vocabulary winning token IDs by batch, rendering, completed block, arm and program. Arm order is replay, swap, rewrite, Q-only edit and unrelated edit. The clean array keeps the unpatched original and rewritten winners. Probe predictions for the designated query are indexed by batch, block, training-label condition (true then shuffled), rendering and program. A tied prediction is a miss.
- The receiver array contains top-token IDs by batch, arm, rendering and program. Arm names appear in receiver_arms. In q27.npz, edits retains the target and off-target outcomes for blank, matched and peer states. Original outcomes come from receiver. The eight bare digit IDs are 15 through 22 across the three models. Off-alphabet winners count as misses.
- fixed.npz contains full-vocabulary winners for A at x and C and U at u, and eight bare candidate logits for each C and U trial. Dimensions are setting (40 at gain 2, 48 at gain 1), exit alphabet (0–7, 2–9), batch, rendering, prompt and program, with a final candidate dimension for scores.

These records reproduce statistics conditional on the saved predictions and fitted probes. They do not support new forward passes or probe refitting. The earlier 256-program steering cohort is separate.

### Eight-query records

query_tokens.npz holds the winning token IDs for all eight queries on each copied table C under the fixed block-40, gain-2 intervention with exits 0–7. Array C has dimensions batch, rendering, program, package. The file supports the modal-token lower bound in supplement/bounds.py. The designated u column is checked against fixed.npz.
