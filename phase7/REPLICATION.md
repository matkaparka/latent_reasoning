# Phase 7 replication

## Verify the results on CPU

Extract the entire ZIP in a new folder. In that folder use Python 3.12 with NumPy 2.3.5. NumPy is the only external dependency for this step. Leave Python assertions enabled.

~~~sh
python -B verify7.py
~~~

The verifier runs offline. It checks the file digests, copies the 162 raw prediction files into a temporary directory, reconstructs the 27 analysis files, and compares every array including the missing-value masks. It then runs the following commands there.

~~~sh
python -B analyze7.py q27 q4 l8
python -B position7.py q27 q4 l8
python -B audit7.py --compare --no-history
~~~

A successful run prints PASS after comparing all 16 CSVs and the independent audit totals. The comparison requires exact headers, row order, labels, integer counts and missing fields. It tolerates floating-point roundoff up to an absolute difference of 1e-8 or a relative difference of 1e-10. The verifier leaves the extracted files unchanged. It needs no checkpoint, tokenizer, PyTorch installation, network access or GPU.

The CPU check reproduces calculations on saved predictions. The archive includes the counts of direct model-hook checks recorded during inference. Repeating those forward passes needs the model environments described below. The independent audit skips comparisons against prior study archives, which are outside this release.

## Study design

Read **protocol.md** for the frozen design. The deterministic prefix contains 48 programs from each of three existing test batches. There are 144 logical programs, each rendered with digits, Chinese numerals and Greek letters at all three checkpoints. These measurements overlap earlier data. Renderings and checkpoints share programs.

| Key | Checkpoint | Boundary after block |
| --- | --- | --- |
| q27 | Qwen/Qwen3.8-27B | 51 |
| q4 | Qwen/Qwen3-4B | 24 |
| l8 | NousResearch/Meta-Llama-3.1-8B-Instruct | 16 |

**results/primary7.csv** contains the six prespecified specificity comparisons and 15 prespecified order contrasts. **results/bootstrap7.csv** gives the random seed and grouping parameters. Each of 10,000 paired draws samples six groups of eight programs with replacement within each seed. The two families have separate Bonferroni adjustments. The adjusted tail estimates are approximate with 18 groups.

X measures the difference in selecting a replacement digit between matching and opposite edits. C subtracts the average of the two control-coordinate effects from the effect of changing the queried coordinate. The _pp columns express these effects in percentage points. For accuracy, use the unpatched and exact token counts. The effects characterize the patched system and do not by themselves identify an intact algorithm.

**analyze7.py** documents the denominators, six donor edges, tracking and coherence criteria, clean subsets and other descriptive analyses. The positional analyses in **position7.py** and the three position CSVs are exploratory. The slot-versus-label breakdown was chosen after observing the shuffled-table effect.

## Archive layout

- **PROVENANCE.json** records checkpoint revisions, weight manifest names, frozen research-file digests and software versions. **SHA256SUMS.txt** covers every distributed file except itself.
- **inputs_phase.py**, **design.py**, **design7.py** and **schema7.py** generate the logical programs and index the experiment. **inputs7.json** records token-ID hashes for the full input banks. Only the specified 48-program prefix of each bank is scored.
- **results/parts** contains the six inference groups per checkpoint, seed and rendering. **results/verified.json** lists their collection digests. **combine7.py** merges them with the regenerated program metadata into **results/work**.
- In each merged NPZ, Y_token indexes intervention cell, recipient, donor and program. Base predictions index layout, arm and program. Null replays index layout, recipient and program. Each score array adds a final axis for the ten digit logits. Token arrays contain the winner over the full vocabulary. The bare array maps each digit to its token ID. Unmeasured intervention entries have token -1 and NaN logits.
- **results/audit7.csv** checks design identities. The separate audit in **audit7.py** checks the saved data, recounts outcomes and reproduces primary intervals independently. **results/audit7.json** contains the self-contained checks and digests. Three audit7_ CSVs give the recounts.

## Optional fresh model inference

Use a separate, empty Linux working directory. Copy the top-level research scripts and JSON files there, keeping the original results untouched. Obtain the exact revisions listed in **PROVENANCE.json** separately under the applicable model terms. Place the checkpoint and tokenizer files in model_q27, model_q4 and model_l8. The archive distributes no weights. With the tokenizers library available, check the frozen prompt banks first.

~~~sh
python -B pre7.py
mkdir -p parts meta
~~~

Use a CUDA GPU with enough memory for full BF16 batches of 48. The scripts use native PyTorch SDPA. Use separate Python environments for the two dense models and the hybrid model. Consult **PROVENANCE.json** for recorded runtime versions. Both use Accelerate 1.15.0. The dense models use Transformers 4.57.3, huggingface-hub 0.36.0 and tokenizers 0.22.2. The hybrid model uses Transformers 5.20.2, fla-core 0.6.2, flash-linear-attention 0.6.2, einops 0.8.2 and Triton 3.9.0.

~~~sh
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
export TOKENIZERS_PARALLELISM=false
# In the dense environment
python -B run7.py q4 0
python -B run7.py l8 0
# Switch to the hybrid environment
python -B run7.py q27 0
~~~

Each run checks rendered inputs against the saved token-ID hashes and skips completed parts. After all three runs, use the CPU environment in this fresh directory.

~~~sh
mkdir -p results/parts
cp parts/*.npz results/parts/
python -B combine7.py
python -B analyze7.py
python -B position7.py
python -B audit7.py --compare --no-history
~~~

Compare the resulting tables with the archived ones. Kernel choices and numerical precision can affect fresh model predictions near ties. Raw file hashes also depend on run timings and compression. The archive verifier is intended for the original extracted release.
