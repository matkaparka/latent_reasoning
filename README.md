# Query-dependent row selection after hidden-state transplants in language models

Which table entry influences a language model after a hidden-state transplant? Six donor prompts give the same answer to every package question. A pair of donors differs in the room assigned to one package. We transplant the question states, change an exit in the recipient, and measure whether sensitivity to that change follows the question.

With both sets of tables fixed across questions, the queried assignment strictly led for all three questions in **87.7–97.5%** of renderings with exits first and **3.0–6.7%** with packages first. The ranges span three frozen checkpoints at fixed blocks. Each checkpoint saw the same 144 programs rendered in three alphabets. These rates measure edit sensitivity. Predicting the inserted digit is an error on the literal task.

The planned primary analysis uses a one-to-one recipient and the fixed-table design was a planned validation. The tie and margin analyses are exploratory. The interventions test the patched computation. They leave open how the intact model solves the task.

## Recompute the results on CPU

Use Python 3.12 in a fresh environment with assertions enabled. No model weights or GPU are needed for this step. The [versioned data release](https://github.com/matkaparka/latent_reasoning/releases/tag/v1.0.0) contains the three original archives (about 293 MB total). Download them into a directory named **assets** without unzipping them. The following commands use GitHub CLI for the download. Manual download from the link works too.

~~~sh
git clone --branch v1.0.0 https://github.com/matkaparka/latent_reasoning.git
cd latent_reasoning
python -m pip install -r requirements.txt
gh release download v1.0.0 --pattern "*.zip" --dir assets
python -B reproduce.py check
python -B reproduce.py main
~~~

* **check** verifies the three SHA-256 hashes and the archived source snapshots against the tracked code without running the experiments.
* **main** needs the phase 7 and 8 archives only. It verifies the new predictions, rebuilds the query matrices, compares the three main tables, checks supplementary results and writes plots under **work/analysis/figures/**. Inspect **work/analysis/recomputed-tables.tex** and the CSVs there.
* **all** also verifies the earlier experiments and the first six-donor cohort. Run `python -B reproduce.py all --work work-full` with a new output directory. Allow several GB of disk space. Checks on a CPU can take several minutes.

All calculations run offline after the files and dependencies are installed. Use a short writable path on Windows. Keep the ZIPs intact. The script refuses to overwrite an existing working directory. The pinned checks use the verified source snapshots inside the archives, so modified code should be evaluated separately.

## Experiments and source files

| Directory | Contents | Corresponding archive |
| --- | --- | --- |
| [phase8](phase8/REPLICATION.md) | Independent six-donor replication, fixed and matched query rotation, order and span controls | phase8-replication.zip |
| [phase7](phase7/REPLICATION.md) | Initial six-donor comparisons and layout controls on a subset of the second permutation study | phase7-replication.zip |
| [earlier](earlier/README.md) | Development, probes, permutation studies, three-cycles and crossed layouts | replication.zip |
| [analysis](analysis/README.md) | Table and figure generation, paired ties, reversals, margins and group deletion checks | Uses both phase 7 and 8 archives |

The first three directories expose the analysis and inference scripts for inspection. Their local instructions assume a complete extraction of the corresponding archive, including inputs, manifests and prediction files. The **analysis** directory supersedes the historical figure-source.zip reference in the earliest archive. See the [rotation protocol](phase8/protocol.md) and [readout definitions](analysis/nn4_stats_README.md) for exact comparisons.

## Inference

The CPU workflow checks results from saved predictions. Running the model interventions again is separate. See the per-study instructions for prompt construction, model-specific dependencies and checkpoint access. The archives include synthetic tasks and saved model outputs. They do not include model weights, access credentials or a manuscript. Use the model providers' terms for each checkpoint.

When reporting results, record [v1.0.0](https://github.com/matkaparka/latent_reasoning/tree/v1.0.0), the relevant archive in [SHA256SUMS.txt](SHA256SUMS.txt) and whether predictions were reused or regenerated.
