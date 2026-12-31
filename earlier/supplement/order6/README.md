# Donor and recipient table order in hidden-state transplants

This directory contains a paired 2 × 2 study of table order. It combines the original same-order transplants in `phase5/` with the crossed transplants in `phase6/`. The two runs use the **same 768 programs**. The second run follows up an observed layout effect. Its repeated measurements check comparability and add no independent programs.

## Offline reproduction

First run the two commands in the root README to restore the archived files and populate this study. To run this analysis again, keep `phase5/` and `phase6/` together. From the directory containing this README, run the following command with Python and NumPy. The CPU environment used Python 3.12 and NumPy 2.5.4. Keep assertions enabled and leave `PYTHONOPTIMIZE` unset.

    python -B verify.py

No network, GPU, tokenizer, model weights or other study archive is needed. The final message is `All checks passed.` For a quick integrity check alone, run `python -B verify.py --hashes-only`. Keep the original line endings because checksums cover file bytes.

The driver verifies the SHA-256 manifest, runs the analyses, invokes the independent audit and compares all three regenerated CSVs in `phase6/results/` with `expected/`. The absolute tolerance for numeric cells is 1e-8. Repeating the command replaces the generated tables. The archived predictions and references remain unchanged.

| Program | Output or check |
| --- | --- |
| `phase6/analysis6.py` | Writes `cells6.csv` for the four cells and `effects6.csv` for paired estimates and intervals. |
| `phase6/compatible6.py` | Writes `compatible6.csv` for transfers using the original mappings and for the shared-rule analysis on a restricted subset. |
| `phase6/audit6.py --compare` | Prints a JSON report. Reconstructs inputs using the earlier audit, verifies paired records, checks replays and independently recounts selected rows and intervals. |

To inspect only the audit after a full run, use `python -B phase6/audit6.py --compare`. Check the `complete` and `ok` fields and the per-model comparisons. A difference in a saved winner or logit under an expected exact replay fails the audit. The forward-hook tests ran during inference. The CPU audit checks their recorded flags.

## Identify the four cells

P maps a package to a room. Q maps a room to an exit. In layout 0 the prompt shows P then Q (PQ). In layout 1 it shows Q then P (QP). The lookup always applies P first. A transplant replaces the recipient's hidden states from the question through the answer cue with the donor's at the indicated block. Table positions retain their recipient states. The suffix tokens and positions agree across layouts.

Read `cell` as a two-character string, **donor first**. Read `contrast` as text too. Array indices below start at zero.

| Cell | Donor | Recipient | Source of patched winners and logits |
| --- | --- | --- | --- |
| `00` | PQ | PQ | Phase 5, `Y_token[0]` and `Y_score[0]` |
| `01` | PQ | QP | Phase 6, `Y_token[0]` and `Y_score[0]` |
| `10` | QP | PQ | Phase 6, `Y_token[1]` and `Y_score[1]` |
| `11` | QP | QP | Phase 5, `Y_token[2]` and `Y_score[2]` |

Phase 5 index 1 is a deeper-block sensitivity check. The factorial analysis excludes it. In phase 6, `diag_token` and `diag_score` repeat the two same-order cells for four donors and seven recipients. The audit checks these against phase 5. Phase 6 also stores unpatched outputs in `base_*` and identity replays in `null_*`. The original donor `A` transferred across orders is an intervention even when both prompts have identical mappings.

Each `results/patch/` contains 27 original NPZ files, one per checkpoint, batch index and room alphabet. The batch seeds are 2750207, 2750239 and 2750281, with 256 programs each. Room labels are digits (`num`), Chinese numerals (`cn`) or Greek letters (`gr`). The Y arrays index the site or crossing, recipient, donor and program. Scores have one additional axis for the ten bare digit logits. Token arrays give the winner over the entire vocabulary. Unrecognized tokens are misses. The arrays omit full-vocabulary scores, weights and hidden tensors.

## Recreate the primary contrasts

In `cells6.csv` select `donor=tie`, `family=pooled`, `sample=all` and `edit=novel`. Within a pair the two donors agree on Q and all eight composed answers. They map the queried package to different rooms. A matching edit writes one previously unused exit digit at the donor's room in the recipient. An opposite edit writes that same digit at the other donor's room. Each preserves the original task answer.

For each layout pair, `X_pp` is 100 times the difference between the matching and opposite replacement hit rates. All 9,216 paired comparisons per model and cell enter this estimate, including trials where the original transplant failed to return the old room exit. This count combines the 768 programs, three renderings, two donor orientations and two unused digits. `X_logit` applies the comparison to the replacement logit minus the original answer's logit. `T_pp` requires a prior old-exit hit and compares matching with unrelated edits.

In `effects6.csv` apply the same filters and select `measure=X_pp`. Let Xij denote the estimate in cell ij.

| `contrast` | Calculation |
| --- | --- |
| `donor` | ((X10 − X00) + (X11 − X01)) / 2 |
| `recipient` | ((X01 − X00) + (X11 − X10)) / 2 |
| `interaction` | X11 − X10 − X01 + X00 |

`mean` gives the point estimate. `lo` and `hi` give pointwise 95% percentile intervals. `lo_bonf` and `hi_bonf` use quantiles 0.025/9 and 1 − 0.025/9 for the nine primary contrasts across the three checkpoints. The 10,000 paired draws use seed 20270106, resampling 32 groups of eight programs within each batch. Repeated observations and checkpoints stay together. These intervals condition on the chosen tasks and blocks.

The ordinary cycle uses `donor=cycle`. Other controls cover unrelated donors, single-table changes, the original donor, no transplant, a repeated exit and an unrelated edit. `coherent14` requires both designated old exits, four matching replacements and eight preserved old exits on opposite and unrelated edits. `coherent42` requires all 14 checks in every room alphabet for a single program. These measure tracking under intervention. The unpatched task accuracy is a separate outcome.

For novel shared-rule edits, `common_clean` requires the original, both donors and six edited recipients to be correct without intervention in both layouts. In `compatible6.csv`, `stable_control` further requires original-donor transplants to preserve the task answer on all seven recipient prompts in every cell. This additional selection uses patched outcomes and is descriptive. Consult `phase6/protocol.md` for the design and `phase6/analysis6.py` for all column and subset definitions.

## Provenance and optional GPU reproduction

Each phase contains its original inference code, protocol, input hashes and model file manifests. `results/complete.json` records the prediction digests, source digests, hardware and dependency versions. `plan.json` retains the original source hashes. The archive omits deployment and download scripts. The audit lists these omitted names and the original preflight script. `portable/precheck.py` uses only the supplied local snapshot. The release manifest covers this adaptation as well as the analysis, audit and launcher files.

| Code | Checkpoint repository | Revision | Main block | Local directory |
| --- | --- | --- | ---: | --- |
| `q4` | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | 24 | `model_q4/` |
| `l8` | `NousResearch/Meta-Llama-3.1-8B-Instruct` | `d10aef7999a2b5ba950ab3974312feeedbfe0b77` | 16 | `model_l8/` |
| `q27` | `Qwen/Qwen3.8-27B` | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | 51 | `model_q27/` |

For new predictions, use Linux with symbolic links, a BF16-capable CUDA GPU visible as device 0, and the recorded software versions. Block numbers count completed blocks from one. The original mini-batch size is 64. Set the shell variable `SCRATCH` to a dedicated absolute directory outside this archive. Place the three local snapshots directly under it using the names in the table. Use a fresh directory for each independent run.

Run the following commands from the archive root. Each `local.py` invocation verifies the snapshot files and tokenized inputs, then runs that checkpoint in both phases. Append `--preflight` to any launcher command to stop after checking the snapshot and inputs. Use a Transformers 4.57.3 environment for the first two commands.

    python -B local.py "$SCRATCH" q4
    python -B local.py "$SCRATCH" l8

Switch to the recorded Transformers 5.20.2 environment for the hybrid checkpoint. It also uses the recorded Triton and fla-core versions, flash-linear-attention 0.6.2 and einops 0.8.2.

    python -B local.py "$SCRATCH" q27

After all three checkpoints finish, use the CPU environment for the separate recount.

    python -B verify.py --fresh "$SCRATCH"

The launcher writes separate plans, work files and results under the two scratch phase directories. The fresh recount checks the new runs against one another and writes CSVs under the scratch `phase6/results/`. It skips comparisons with the archived CSV values. Hardware and kernel differences may affect close decisions. The default `verify.py` always recounts the archived observations.
