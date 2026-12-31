# Query-specific effects of hidden-state transplants in language models

## Development, both 768-program studies and the crossed-order comparisons

The companion archive phase7-replication.zip contains the 144-program subset with new interventions. Its results are paired measurements on existing programs. Extract the two archives in separate folders. See figure-source.zip for the new plot and table scripts.

This archive contains the code and data for the analyses. It includes the full-vocabulary winning token IDs, selected logits, program specifications and evaluation scripts for the fixed-donor studies. It also includes saved observations or aggregate reports for the accompanying tests. All standard checks run locally on a CPU. They need no network, model weights, tokenizer, GPU or TeX installation.

## Run from a clean extraction

Extract the full ZIP to a short writable path. Leave room for the extracted archive and at least 1 GB of additional working space. Use Python 3.12 with NumPy. The packaged recount was tested with NumPy 2.3.5. Keep assertions enabled, leave *PYTHONOPTIMIZE* unset and preserve the original line endings. From the directory containing this README, run

    python -B restore.py
    python -B verify.py
    python -B check_layouts.py

1. **Restore the observations.** The first command reconstructs 81 NPZ files and checks 2,889 NPY members using SHA-256. The script reverses a lossless rearrangement of the bytes. If local DEFLATE produces different bytes, it automatically switches to uncompressed NPZ containers with the identical arrays. The option `--stored` selects this mode explicitly. Use a fresh extraction to switch modes. `SHA256SUMS.txt` covers all distributed files except itself, before restoration. The archive includes both sets of metadata under `compact/`.
2. **Recompute the analyses.** The second command runs the study scripts in order, rebuilds the inputs and checks archived controls. The fixed-donor analyses each check 27 prediction files and compare regenerated tables with CSV references. A successful run ends with `All checks passed.` The study directories contain the resulting tables and audit records. This step does not repeat inference, train models or refit probes.
3. **Check the main layout contrasts independently.** The third command is a separate short implementation. It reads the restored winner IDs, iterates over individual trials and compares its counts with the archived reference CSVs. It prints 12 rows and checks nine paired point contrasts without importing the study analyses. This check does not recompute confidence intervals. The second command handles those.

### Interpret the independent check

The first order digit identifies the donor layout and the second identifies the recipient layout. A 0 means packages first and a 1 means exits first. Restricting the calculation to shared-rule donors and previously unused exit digits gives, per model and layout,

| Quantity | Computation | Denominator |
| --- | --- | ---: |
| Match and opposite | Count replacement winners on the corresponding and opposite recipient rows | 9,216 paired trials |
| X in percentage points | 100 times the difference of those two counts divided by 9,216 | 9,216 paired trials |
| All 14 | Require both designated old exits, all four matching replacements and all eight preserved old exits after opposite or unrelated edits | 2,304 program–alphabet pairs |
| All 42 | Require all 14 checks for each of three alphabets on the same program | 768 programs |
| Same task | Count correct answers when donor and recipient use the original mappings and query, without edits | 2,304 program–alphabet pairs |

For example, Qwen3.8-27B with packages first on both sides has 617 matching and 165 opposite winners, giving 4.90 percentage points. With exits first on both sides, the counts are 8,791 and 480, giving 90.18 points. Each estimate concerns differences across paired edits. The all-14 and all-42 columns describe a stricter form of consistency.

### Scope of the numerical checks

The main verifier also checks selected numerical rows using the frozen excerpts of 36 tables in `supplement/table_rows.txt`. These rows are reference data. Their labels describe the original analysis and may differ from the presentation in the article. The verifier does not parse the journal PDF, check every statement in the article or evaluate the scientific interpretation of a result. Keep this directory separate from the LaTeX sources so the table checks use the archived excerpts. After a full recount, these four commands rerun only the corresponding table checks.

    python -B supplement/check_tables.py
    python -B supplement/fresh_tables.py
    python -B supplement/tied_tables.py
    python -B supplement/order6_tables.py

## Reading the results

### Checkpoints and pairing

| Checkpoint | File code | Main block |
| --- | --- | ---: |
| Qwen3.8-27B | `q27` | 51 |
| Qwen3-4B | `q4` | 24 |
| Llama-3.1-8B-Instruct | `l8` | 16 |

Replace `MODEL` below with the file code. Block numbers count completed blocks from one. At the main site, the transplant covers the question through the answer cue and leaves both recipient tables in place. The primary scoring mode `token` requires the bare digit to win over the entire vocabulary. Keep exit codes as text when importing CSVs so leading zeros survive.

The eight-exit and shared-rule studies each use a distinct sample of 768 programs. The crossed-layout follow-up reuses the shared-rule sample. Each sample has three batches of 256 programs rendered with digits, Chinese numerals and Greek letters as room labels. The paired bootstrap resamples groups of eight programs within batches. It keeps the renderings, orientations, edits, blocks and checkpoints of a program together. Both studies use blocks chosen on earlier development data.

### Eight-exit study

Open `supplement/fixed/results/`. In `payload_MODEL.csv` select `mode=token`, `subset=pooled`, `scope=all`, `donor=cycle` and the main `layer` above. The replacement duplicates an exit elsewhere in the table.

- For strict tracking **T**, the transplant must first return the donor room's old exit. Count how often the same donor then yields the replacement after editing the matching row (`follow_target`) or an unrelated row (`follow_off`). The difference divided by all oriented trials, expressed in percentage points, is `primary_pp`. The field `marginal_pp` drops the old-exit requirement.
- `cycles_MODEL.csv` reports the room-versus-rule contrast **D** before recipient edits. `paired_models.csv` gives intervals and between-model comparisons.
- `supplement/crossed.py` writes `crossed.csv`. It compares matching and opposite rows without requiring the old exit and checks the disagreement counts. `supplement/ungated.py` extends this exploratory analysis across blocks and donors in `ungated.csv`. Select `donor=cycle` and `reference=opposite` for the winner contrast `hit_pp` and its logit counterpart `margin`. Separate columns give changes in the replacement and original-answer logits.

### Shared-rule study with unused exit digits

Open `supplement/tied/results/`. In `summary5_MODEL.csv` select `site=main`, `mode=token`, `edit=novel`, `subset=pooled` and `donor=cycle` or `donor=tie`. The latter denotes the shared-rule pair. These two donors agree with each other on the entire second table and all eight composed answers. Relative to the recipient, one unqueried package changes its answer. Each unused digit is tested separately.

- The primary measure **X** is `X_pp`, the difference in replacement hit rates between matching and opposite rows, in percentage points. All trials enter regardless of the pre-edit response. The historical field `primary_pp` still gives **T**. The score contrast `X_logit` uses the replacement minus original-answer logit margin.
- In `ci5_MODEL.csv`, use the same filters plus `measure=X_pp` and `contrast=level`. Use the fields `lo_bonf` and `hi_bonf` for the six primary estimates with family-wise adjustment. The fields `lo` and `hi` give pointwise intervals. The net comparisons subtract the matched controls `unrelated` and `tieO` for cycle and shared pairs, respectively.
- `sweep5_MODEL.csv` counts transfers that follow both unused digits in separate edits. `site=next` moves one block deeper. `site=reverse` exchanges the two table sections in both donor and recipient at the main block.
- `supplement/order5.py` writes `order5.csv` for the exploratory paired layout comparison. `pq` presents the package table first and `qp` presents the exit table first. `delta_pp` subtracts PQ from QP. Joint events such as `coherent_both` use one program rendered in one alphabet as the unit. The script documents the full event definitions and the common unpatched-correct subset.
- `supplement/paired_bounds.py` then writes `paired_bounds.csv`. With the recipient fixed, a deterministic predictor that sees only the shared rule and composed answers must give the same prediction for both donors. Each pair with different winning tokens forces at least one mismatch. Half the fraction of disagreeing pairs therefore bounds the predictor's mismatch rate from below. The file also counts programs that pass all 14 checks in each of the three room alphabets.
- `supplement/position5.py` writes `position5.csv`. Within each edited recipient, compare matched and opposite donors. The rows split pairs by whether the edit occupies the earlier or later of the two candidate positions in the exit table.

### Crossed donor and recipient order

The follow-up adds the two crossed directions on the same 768 programs as the shared-rule study. It uses the same checkpoints, main blocks, three room alphabets, and two unused digits. The analysis counts each original layout once. Reruns check the saved outputs on four donors and seven recipients for both original layouts.

After the recount, open `supplement/order6/phase6/results/`. Keep the `cell` field as text. Read the donor order first and recipient order second. The digit 0 means packages first and 1 means exits first. The four cells 00, 01, 10 and 11 thus give the original order, reversed recipient only, reversed donor only and both reversed.

- In `cells6.csv`, select `donor=tie`, `family=pooled`, `sample=all` and `edit=novel`. Compare `X_pp`, `coherent14` and `coherent42` separately. Their denominators are 9,216 paired trials, 2,304 program–alphabet pairs and 768 programs.
- In `effects6.csv`, keep those filters and use `measure=X_pp`. Contrasts `donor`, `recipient` and `interaction` give the nine follow-up comparisons across the three checkpoints. Use `lo_bonf` and `hi_bonf` for the adjusted intervals.
- In `compatible6.csv`, `sample=all` with `measure=original_correct` gives same-task accuracy. The `stable_control` subset requires all seven original-donor transfers to preserve the answer in each cell, as well as correct unpatched answers in both layouts. It is a sensitivity analysis conditional on control interventions.

The archive stores the original 27 same-order predictions once. The root verifier runs `supplement/prepare_order6.py` to copy them from `supplement/tied/data/` and check them against the follow-up manifest. To repeat the follow-up alone, run that preparation script from the extraction root, then change to `supplement/order6/` and follow its README. The new 27 crossed-order files and all original files have distinct provenance records. The follow-up verifier checks 480 independently reconstructed entries and compares the three table files to their saved references.

### Development and additional analyses

`supplement/paired/` contains the rotating block selection, cross-model comparisons and isolated receiver analyses. `supplement/cycles/` contains the earlier three-cycle pilot on the same development programs. The pilot has no recipient edits. `supplement/bounds.py` checks the pilot triples, score interaction and steering bounds. The nested `supplement/README.md` covers the separate initial cohort of 256 programs. Some secondary analyses use aggregate reports in `supplement/reports/`. Earlier implementation excerpts are in `supplement/methods/`.

### Single-entry identity and construction

The CPU verifier calls `supplement/singleentry.py`. It checks the identities by enumeration and the six mathematical assignments on the 768 archived program indices. It checks changes in table cells, room counts and composed answers. This script verifies the input construction. Model outputs for the first 48 programs per batch are in the separate follow-up archive. To additionally check the rendered prompts with the optional `tokenizers` package, pass a local directory containing the pinned snapshots `model_q27/tokenizer.json`, `model_q4/tokenizer.json` and `model_l8/tokenizer.json`.

    python -B supplement/singleentry.py --tokenizers /path/to/snapshots

## Optional figure generation

This optional step follows a full recount. Install ReportLab in the NumPy environment and put `kpsewhich` on the executable search path. The TeX installation must provide both `.afm` and `.pfb` files for `uhvr8a` and `uhvb8a`. The following commands write PDFs in `figures/`.

    python -B figures/renaming.py
    python -B figures/order.py
    python -B figures/layerbrief.py
    python -B figures/fixedprofile.py
    python -B figures/ungated.py
    python -B figures/direction.py
    python -B figures/transfer.py
    python -B figures/draw.py

The first six scripts each produce a PDF of the same name. `order.pdf` compares all four donor and recipient table orders and `layerbrief.pdf` compares the two cycle measures at offsets from each primary block. The file `ungated.pdf` shows the block profiles without the old-exit requirement. `figures/transfer.py` writes `transfer.pdf`, `transfer_cross.pdf` and `reuse.pdf`. `figures/draw.py` writes `one_cell.pdf` and `readouts.pdf`.

## Optional model runs

For a new inference run, follow the instructions in `supplement/fixed/README.md`, `supplement/tied/README.md`, `supplement/order6/README.md` or `supplement/cycles/README.md` from the corresponding study directory. Each documents its own environment and local model requirements. Keep fresh outputs separate from the archive. Run the offline recount before exploring these optional commands. The supplement omits model weights, hidden states, training trajectories and full-vocabulary logit arrays.
