# Fixed donors with unused exit digits and a shared second table

## CPU reproduction

Extract this directory unchanged and run the following command from it. The offline analysis uses Python and NumPy. We tested Python 3.12 with NumPy 2.5.4. Keep Python assertions enabled. No GPU, network, model files or tokenizer are needed.

    python -B reproduce.py

The command verifies the SHA-256 manifest, rebuilds the programs and token layouts, checks the 27 original prediction files and recomputes the nine statistics tables. It compares the tables with the archived CSVs in expected/ to an absolute tolerance of 1e-8. An independent implementation recounts selected entries from the raw arrays. Outputs appear in results/. The archived files remain unchanged. Temporary hard links to the data are replaced with temporary copies on systems without link support.

## What is held fixed

The three test batches use seeds 2750207, 2750239 and 2750281. Each contributes 256 programs. The same 768 programs occur in every model, room alphabet and intervention. Rooms use digits, Chinese numerals or Greek letters. Per program, eight distinct exit digits are drawn from 0 through 9. The query asks for one digit. Two possible replacement labels d1 and d2 are absent from every donor and from the original recipient. A third label d already occurs at a disjoint recipient address.

The ordinary cycle preserves all eight recipient answers. In the tied condition two donors have exactly the same second table and agree with each other on all eight answers. Compared with the original recipient they change one unqueried package's answer. They differ in which of two rooms t and w the queried package occupies. Both rooms lead to the same donor exit. The recipient distinguishes them. For the tie, the opposite room's exit need not be the prediction obtained by applying the donor's second table to the recipient's original room.

At a given site we reuse each donor's entire question and answer-cue suffix across ten recipients. These include the original and nine edits from crossing three replacement labels with edits at t, w and an unrelated row o. The correct answer to the query never changes. Novel edits remove an old value but create no duplicate. The comparison between an existing and an unused digit also changes the digit identity within a program. The codebooks randomize these identities across programs.

| Checkpoint | Code | Main block | Next block | Reversed layout block | Suffix / prompt tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | q27 | 51 | 52 | 51 | 28 / 197 |
| Qwen3-4B | q4 | 24 | 25 | 24 | 28 / 180 |
| Llama-3.1-8B-Instruct | l8 | 16 | 17 | 16 | 24 / 178 |

Block numbers count completed blocks from one. Site main presents the package table first. Site next changes only the block. Site reverse presents the room-to-exit table first at the original block. All comparisons use each recipient's own table positions. No donor attention cache is transferred. See protocol.md for the analysis plan recorded with the inference code.

## Reading the results

- In summary5_MODEL.csv select site=main, mode=token, edit=novel, subset=pooled and donor=cycle or tie. X_pp is the percentage-point difference in the rate at which the replacement digit wins at the matching row versus the opposite row. Both orientations and both unused digits enter the 9,216 trials from 4,608 oriented transfers. No old-value hit is required. X_logit applies that contrast to the replacement minus original-answer logit margin. X_d and X_a give its two components. The off-row comparison is marginal_pp. The historical field primary_pp measures strict tracking against the off row, which additionally requires an old-value hit. The primary measure of this experiment is X_pp.
- Donors unrelated and tieO are matched controls for cycle and tie respectively. P or Q changes just the indicated table in an ordinary cycle. A uses the unedited recipient as donor. The intact condition uses no transplant. A and intact have the same source in both orientations, so their X_pp cancels identically. Their comparison against o remains informative.
- The duplicate condition uses the existing digit. It provides one record per oriented transfer for old-room counts. The pooled novel condition counts the same old response twice, once per replacement. Mode strict requires a unique winning digit among the ten stored logits and is distinct from strict tracking. The main token mode uses the winner over the entire vocabulary. Every other token is a miss. The clean subset requires correct unpatched responses on the original, both assigned donors and each edited recipient used in that comparison.
- In sweep5_MODEL.csv each oriented transfer contributes once. The both_* counts require following both d1 and d2 at the specified row. The label_* contrasts compare the correct inserted digit with the other held-out digit at a fixed row before comparing rows.
- In ci5_MODEL.csv use measure=X_pp and contrast=level for the corresponding intervals. A hyphen denotes the first condition minus the second. The 10,000 paired bootstrap draws use seed 20270105 and sample 32 groups of eight programs with replacement within each batch. All other factors remain paired. The lo and hi fields give pointwise 95% percentile intervals. The lo_bonf and hi_bonf fields give Bonferroni sensitivity intervals for the six primary comparisons only.
- In audit.json see models, the checkpoint code, pooled and primary for the independent main-site counts and unpatched performance. The script audit5.py also rebuilds 304,128 tokenized inputs from independent layouts and checks all 207,360 identity replays against saved forward results. It verifies flags for direct full-forward-hook comparisons in the first digit mini-batch of each model. These comparisons occurred during inference. The CPU audit does not rerun those hooks.

## Archive layout

Files in data/patch/ retain the original NPZ bytes for every model, seed index and room alphabet. The original data/complete.json lists shard digests, source digests, numerical worker indices, software versions and accelerator types. Names are MODEL_INDEX_ALPHABET.npz, with INDEX in 0–2 and ALPHABET one of num, cn and gr. For each file the trial axis spans 256 programs.

- Y_token has axes site, recipient, donor and program. The sizes are 3, 10, 13 and 256. Read layers, recipients and donors in the archive for exact ordering. Y_score adds a final dimension with ten logits in digit order.
- base_token has axes layout, prompt and program. Its 22 prompts are the 13 donors followed by the nine edited recipients. null_token has axes site, recipient and program. The corresponding score arrays also retain ten digit logits. Bare token IDs are in bare.
- design.py and inputs_phase.py generate the programs. inputs.json pins hashes of tokenized inputs. run5.py performs the interventions, engine.py and dense_engine.py execute the model blocks, and combine.py joins four mini-batches per archive. These files, the model file manifests and protocol.md retain their original digests. The six original environment, download and preflight helpers are replaced by portable/ for local snapshots. The original completion record still includes their hashes.

## Optional inference from local model snapshots

Use a separate writable Linux scratch directory, one compatible CUDA GPU per invocation and a Python environment matching the versions in data/complete.json. The recorded jobs use BF16 and batches of 64. Stage the local snapshots below in that directory. Weights are omitted. The launcher verifies required file sizes and content digests and disables online model access.

| Directory | Repository | Revision | File manifest |
| --- | --- | --- | --- |
| model_q27 | Qwen/Qwen3.8-27B | 37561816e66b5b9153b1b64c10968c18c1e6f4a0 | weights.json |
| model_q4 | Qwen/Qwen3-4B | 1cfa9a7208912126459214e8b04321603b3df60c | q4_manifest.json |
| model_l8 | NousResearch/Meta-Llama-3.1-8B-Instruct | d10aef7999a2b5ba950ab3974312feeedbfe0b77 | l8_manifest.json |

From this supplement directory, run the first two commands with Transformers 4.57.3 and the third with Transformers 5.20.2. The latter also uses the recorded Triton and fla-core versions with flash-linear-attention 0.6.2 and einops 0.8.2. Set SCRATCH to the same separate directory throughout and select one visible GPU. Append --preflight to a launcher command to check just the snapshot and tokenized inputs.

    python -B portable/local.py "$SCRATCH" q4
    python -B portable/local.py "$SCRATCH" l8
    python -B portable/local.py "$SCRATCH" q27
    python -B reproduce.py --fresh "$SCRATCH"

The launcher stages only the inference sources and the local preflight and plan files in the scratch directory. Each command writes its nine shards there. The last model completes the 27-shard run record. Use an unused scratch location for each independent run. The --fresh analysis writes to the scratch results/ directory, checks identities and independent counts, and does not require the fresh statistics to equal the original ones. Different accelerators and kernels can affect close decisions. The default CPU recount always uses the archived observations.
