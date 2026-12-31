# Fixed-donor recipient edits and fresh-program replication

Run the following from this directory in a writable extraction of the supplement.

    python -B reproduce.py

Python and NumPy suffice for the offline analysis. The tested versions were Python 3.12 and NumPy 2.5.4. Keep assertions enabled. The command reads the archived token predictions and candidate logits, reconstructs the experimental inputs, recomputes the counts and intervals and writes `results/`. It needs no network, weights, tokenizer or GPU. Run `python -B readouts.py` afterwards to inspect the results by model. The optional `--plot` flag to `reproduce.py` requires Matplotlib and draws a diagnostic plot.

## Study design

The following describes the plan recorded in `protocol.md`. We preserve that document in its original language because its SHA-256 digest is part of the run record. The fresh programs are sampled from the same distribution as the earlier experiments. The seeds for batch indices 0, 1 and 2 are 1847291, 1847353 and 1847389. Each batch contributes 256 test programs. The 768 pairs of mappings are distinct and have no overlap with the 1,152 pairs used for discovery, calibration and testing in the earlier three batches.

All models see the same programs. Each program has three renderings of room labels, digits (`num`), Chinese numerals (`cn`) and Greek letters (`gr`). Exits are always the digits 0 to 7. The two orientations share an unedited recipient. Together they give 4,608 oriented observations per model, block and patch scope. Both the scope and the block for the main estimates were fixed before running these programs. Block numbers count completed blocks from one.

| Model | File prefix | Fixed block | All blocks | Prompt tokens | Suffix tokens |
|---|---|---:|---|---:|---:|
| Qwen3.8-27B | q27 | 51 | 50–53 | 197 | 28 |
| Qwen3-4B | q4 | 24 | 23–26 | 180 | 28 |
| Llama-3.1-8B-Instruct | l8 | 16 | 15–18 | 178 | 24 |

The full suffix (`all`) begins at the question and extends through the answer cue. The other scopes are the last position alone (`last`) and all earlier suffix positions (`rest`). No scope replaces a table position. An intervention copies the specified donor states into the recipient and reruns the remaining blocks on the full sequence.

### Two paired tests

P maps a package to a room. Q maps a room to an exit. For three distinct packages x, j and u, let a, b and c be their original exits. We ask about x. A three-cycle renames the rooms of x, j and u in P and makes the inverse change in Q. The two-hop answer is preserved for every package. In the forward orientation the donor room under the recipient rule predicts b and the recipient room under the donor rule predicts c. The inverse orientation reverses the predictions. For the matched control a fourth package v takes the place of x in the cycle, with x still queried. The score D is the difference between room and rule hit rates after subtracting their respective matched-control rates. Each control is scored on the corresponding active targets.

For each orientation the same donor tensors are used with the original recipient, a recipient with a changed exit at the donor room, and a recipient with a changed exit at an unrelated room. The two edits write the same digit d. Draw distinct w and z from the packages outside x, j, u and v and set d to the original exit of z. The forward target is the room of j, the inverse target is the room of u, and the unrelated edit changes the exit at the room of w. Each edited recipient differs from its original in one Q value token, has a duplicate exit and preserves the answer a. No edit marks the cell in the prompt.

Strict tracking counts a trial if the original recipient under a patch answers with the predicted room's old exit and the edited recipient under the very same donor answers d. The main contrast subtracts the unrelated-edit count from the target-edit count and divides by all 4,608 trials. The marginal contrast removes the old-exit requirement. The opposite orientation's target is another control. Alternative donors are the original state, the matched unrelated cycle, the P-only cycle and the Q-only cycle. The intact condition uses the recipients' own unpatched outputs. Scoring targets remain fixed across these donor comparisons.

Full-vocabulary winners are the primary observations. An output outside the eight legal tokens misses. The candidate-only check requires a unique maximum among those eight scores. Percentile intervals use 10,000 paired bootstrap draws with seed 20261231. Within each batch we resample the 32 groups of eight consecutive programs with replacement. The draws preserve pairing across models, alphabets, orientations, arms, scopes and blocks. Intervals are pointwise. Subsets, alternative scopes and blocks, and the extra diagnostics describe sensitivity. A zero count does not establish a population probability of zero.

## Reading the archive

- `data/patch/` contains the 27 original NPZ files, one per model, seed index and alphabet. `data/complete.json` contains their SHA-256 digests, software versions, accelerator type, batch size, suffix lengths, blocks and source digests. The 27 files and run record retain their original bytes. Only per-process numerical device indices and elapsed batch durations occur in the data. The device indices distinguish the workers on the same machine.
- For A (original table) and C (copied table), patch arrays have dimensions block, scope, donor and program. For T the dimensions are block, scope, edited recipient, donor and program. Read the order from `A_keys`, `C_keys`, `T_keys`, `T_donors`, `layers` and `scopes`. The base arrays record unpatched outputs. The score arrays add a final dimension with eight digit logits and eight absent space-prefixed variants represented by negative infinity. The token arrays contain full-vocabulary winners.
- `audit4.py` reconstructs the 131,328 tokenized prompt records using independent token layouts and checks every arm against `inputs.json`. It checks all eight answers under joint renaming, both target addresses, the unrelated address, digit assignment, input lengths, suffix boundaries, replay equality and orientation-pair contingency tables. Across 27 files, five recipient types, four blocks and 256 programs there are 138,240 exact identity replays. Identity results are shared across scopes. The first digit batch for each model also compared segmented replay to a full forward hook on original and target-edited recipients at every tested block and scope. The inference scripts enforce these tests and retain validation flags in the files.
- `joint.py` runs both analyses, checks independently counted outcomes across intervention conditions, then computes paired model differences. `manifest.json` records the archived files checked at startup. The analysis verifies 45,576 rows against `expected/` with absolute tolerance 1e-8. The new audit report is `results/audit.json`.
- `cycles_MODEL.csv` reports D, raw and net room and rule rates, logit gaps, the transposition and single-cell controls, and the separate copied-table C/U test. `payload_MODEL.csv` contains strict tracking (`primary_pp`), counts (`follow_target`, `follow_off`), the marginal contrast (`marginal_pp`), the opposite-address comparison (`aligned_pp`) and the count also retaining the old exit after the unrelated edit (`specific`). The `pair_` fields use program-rendering pairs as the unit. The counterpart files with `_ci_` in their names give intervals. The `token` mode uses full-vocabulary winners. The `strict` mode refers to unique legal winners, a separate property from strict tracking.
- For a primary result select `mode=token`, `subset=pooled`, `scope=all` and the model's fixed layer. Select `donor=cycle` in the payload file. The clean cycle subset requires correct unpatched original and cycle prompts in both directions. The clean tracking subset additionally requires correct unpatched answers on the three edited recipients. The matched variants also require both unrelated donor prompts to be answered correctly. `paired_models.csv` reports model estimates in percentage points. A nonempty `subtract` field gives the second model subtracted from the first on paired programs.

## Optional fresh inference

The original run used BF16, full sequence replay, batches of 64 and four 96 GB accelerators with one worker per GPU. Workers claimed separate batches. The portable launcher can process them sequentially on a single compatible Linux GPU. Use a separate scratch directory and the software versions recorded for each model in `data/complete.json`. The two smaller checkpoints use Transformers 4.57.3. The 27B checkpoint uses Transformers 5.20.2 with the recorded linear-attention stack. The archive contains no model weights.

Place local snapshots in the scratch directory as follows. The model manifests record required file sizes and digests.

| Directory | Repository | Revision | Manifest |
|---|---|---|---|
| model_q27 | Qwen/Qwen3.8-27B | 37561816e66b5b9153b1b64c10968c18c1e6f4a0 | weights.json |
| model_q4 | Qwen/Qwen3-4B | 1cfa9a7208912126459214e8b04321603b3df60c | q4_manifest.json |
| model_l8 | NousResearch/Meta-Llama-3.1-8B-Instruct | d10aef7999a2b5ba950ab3974312feeedbfe0b77 | l8_manifest.json |

Copy the eleven original files listed below and the three files from `portable/` into the top level of that same scratch directory. The original source digests also record six environment and download helpers. The portable files replace those helpers, require local snapshots and carry separate digests. The recorded protocol, model engines, intervention code, generator and input checksums are unchanged.

    run4.py  engine.py  dense_engine.py  design.py  inputs_phase.py
    combine.py  inputs.json  protocol.md  weights.json  q4_manifest.json  l8_manifest.json

In the smaller-model environment run `bash infer.sh q4` and `bash infer.sh l8`. In the 27B environment run `bash infer.sh q27` from that same scratch directory. Select one visible GPU for each invocation. Each worker validates the tokenizer output and each completed batch. The last invocation produces `complete.json` and the full set of `patch/` outputs. To audit these fresh files, run `python -B audit4.py PATH_TO_SCRATCH` from this supplement directory. Exact numerical agreement across different kernels or hardware is not guaranteed. The default CPU analysis always reads the provided archive.
