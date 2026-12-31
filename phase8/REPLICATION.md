# Independent six-donor replication and query rotation

## Verify the archived results

Extract the complete ZIP into an empty directory. From that directory, use Python 3.12 and NumPy 2.3.5 with assertions enabled.

~~~sh
python -B verify8.py
~~~

The check runs offline on CPU. NumPy is the only external dependency. It leaves the extracted files unchanged and uses a temporary directory for all reconstructed data. Allow space for another copy of the raw predictions, both sets of merged arrays and the derived tables.

The verifier checks the SHA-256 manifest, reconstructs the logical history and tests for duplicate table pairs. It copies 162 raw archives and the earlier cohort's group summaries into an isolated folder. It then runs the following commands against the copied data.

~~~sh
python -B combine8.py
python -B analyze7.py
python -B position7.py
python -B audit7.py --compare
python -B compare8.py --prior no_prior_archive
python -B analyze8.py
python -B audit8.py
python -B within8.py
~~~

The verifier compares the names, shapes, dtypes and values of every array from 27 fixed-query and 27 rotation files via compression-independent digests. It checks 27 derived CSVs and both audit summaries. Counts, headers, row order, labels and empty fields must agree exactly. Floating-point values may differ by up to 1e-8 in absolute value or 1e-10 in relative value. A successful run prints PASS.

These CPU checks use saved predictions. Checking the input tokenization and repeating the forward passes require the additional tools described below. The recorded hook checks count batches run during inference.

## Design and denominators

See **protocol.md** for the frozen design. The new generator roots are 38164019, 38164061 and 38164103. Each contributes six consecutive balanced groups of eight test programs. The 144 logical programs are each rendered in three room alphabets at three checkpoints. Each checkpoint therefore has 432 rendered inputs per complete condition. Inference uses the same intervention boundaries as the earlier experiment.

| Key | Checkpoint | Boundary after block |
| --- | --- | --- |
| q27 | Qwen/Qwen3.8-27B | 51 |
| q4 | Qwen/Qwen3-4B | 24 |
| l8 | NousResearch/Meta-Llama-3.1-8B-Instruct | 16 |

P maps packages to rooms. Q maps rooms to exits. PQ and QP specify table order. The six donor names list the assignments of packages x, m and z to rooms t and w in that order. Within each donor, changing the query changes a single question token. Under receiver M, the original receiver swaps the rooms of x and the queried package to preserve the same correct answer. Under receiver F, the three packages share a room. Both donor and receiver tables then remain fixed across queries. An F in a layout name denotes neutral filler, independently of the receiver designation.

For each edit, compare the frequency of emitting the inserted digit at the matching and opposite room. This difference is X. At query i, D[i,k] averages the two edges on which only assignment k changes. The original x test uses C = D[x,x] − (D[x,m] + D[x,z])/2. The rotation test uses K = ((D[m,m] − D[m,z]) + (D[z,z] − D[z,m]))/2, omitting x. These effects describe responses to an intervention. The inserted digit differs from the correct answer. Check the unpatched counts separately for accuracy. The aggregate K can be positive even when some row maxima do not follow the query.

Each bootstrap replicate samples six groups of eight with replacement within each seed. The same draw applies to every alphabet, model and intervention. The current cohort uses 10,000 draws with PCG64 seed 2026123108. Adjusted intervals use separate Bonferroni families for the six C estimates, 15 shared-rule order comparisons, six M rotation estimates and six F rotation estimates. Extreme percentiles have limited precision with 18 groups.

## Archive guide

- **PROVENANCE.json** records the frozen research files, checkpoint revisions, runtime versions and merged-array digests. **SHA256SUMS.txt** covers every shipped file except itself.
- **inputs7.json** and **inputs8.json** contain hashes of rendered banks for all 256 test items per seed. The scored prefix uses the first 48 only. **input_audit8.json** records template checks and the comparison with earlier generators. **pre8.py** can reconstruct the logical history using NumPy alone.
- **results/parts** holds the 162 inference outputs. **results/verified.json** records collection hashes. Each NPZ contains the full-vocabulary winning token and ten digit logits. The bare array maps digits to vocabulary IDs. A token of −1 with NaN scores marks unmeasured entries. The scalar gpu records the local worker index.
- **combine8.py** uses **combine7.py** to reconstruct **results/work** and then builds **results/rotate**. In work, Y_token indexes cell, recipient, donor and program. In rotate, it indexes cell, variant, recipient, donor and program. The six variants are Mx, Mm, Mz, Fx, Fm and Fz. Base and null arrays use layout, optional variant, arm or recipient, and program. Score arrays add a final digit axis. Mx in PQ and QP reuses the exact original x outcomes. Never count those outcomes twice. Some state-identical six-donor interventions reuse a previous prediction after exact checks during inference.
- The file number 7 denotes the replicated design. **results/primary7.csv** and **results/six7.csv** describe the new x sample. **results/cells7.csv** gives control counts and **results/position_ci7.csv** gives exploratory slot tests. **results/reference7.csv** is the historical input for **compare8.py**. It stores one mean per endpoint and eight-program group, together with hashes of the logical and recoded table pairs. **results/replication.csv** compares independently resampled cohorts. The earlier raw archives are outside this release.
- **results/primary8.csv** contains the twelve K comparisons. **results/matrix8.csv** gives full query-by-assignment matrices. **results/edges8.csv**, **results/overview8.csv**, **results/effects8.csv**, **results/donor8.csv** and **results/unpatched8.csv** document edge counts, controls, intervals and unpatched behavior. **results/within8.csv** gives descriptive within-program switching rates.
- **audit7.py** and **audit8.py** independently reconstruct the main estimates from saved winners. The released audit JSONs contain selected checks and totals. Rerunning the audits also creates local hashes of the reconstructed NPZ files.

## Optional new inference

Use a separate Linux directory. Copy the top-level Python scripts, JSON files and **results/reference7.csv** there, preserving the results subdirectory. Obtain each checkpoint at the revision recorded in **PROVENANCE.json** subject to its license. Place local files in model_q27, model_q4 and model_l8. The package contains no model weights. With the tokenizers library installed, verify the input banks first.

~~~sh
python -B pre7.py
python -B pre8.py
mkdir -p parts meta
~~~

Use an adequately sized CUDA GPU for BF16 batches of 48. The original runs used 96 GB per GPU. Use separate environments for the dense models and the hybrid checkpoint. See **PROVENANCE.json** for recorded versions. The dense environment uses Transformers 4.57.3, huggingface-hub 0.36.0 and tokenizers 0.22.2. The hybrid environment uses Transformers 5.20.2, fla-core 0.6.2, flash-linear-attention 0.6.2, einops 0.8.2 and Triton 3.9.0.

~~~sh
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
export TOKENIZERS_PARALLELISM=false
# Dense environment
python -B run8.py q4 0
python -B run8.py l8 0
# Hybrid environment
python -B run8.py q27 0
~~~

Each run checks the token-ID manifests and skips completed parts. For a new local run, copy the parts and create a fresh collection digest before running the eight analysis commands above.

~~~sh
python -B - <<'PY'
from pathlib import Path
import json, shutil
from verify8 import PARTS, sha
folder = Path("results")
(folder/"parts").mkdir(parents=True, exist_ok=True)
for name in PARTS:
    shutil.copyfile(name, folder/name)
(folder/"verified.json").write_text(json.dumps({"parts": {n: sha(folder/n) for n in PARTS}}))
PY
~~~

Compare the new estimates with the archived results. Near ties, numerical precision and kernel choices can change winners. Fresh raw file hashes also depend on run times and compression. Only run the archive verifier on the unmodified release.
