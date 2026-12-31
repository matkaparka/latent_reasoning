# Paired winner and logit-margin checks for query rotation

The reported analyses use the same archived outputs as the article. The split of failures, the paired margin classifications and the deletion ranges are post hoc descriptive analyses. They introduce no new models or examples.

## Rebuild on CPU

Use Python 3.12, NumPy 2.3.5 and enabled Python assertions. Extract phase8-replication.zip into phase8/ alongside nn4_stats.py, nn4_stats.csv and nn4_stats.tex. Run from the directory containing the three nn4_stats files.

~~~sh
cd phase8
python -B combine8.py
cd ..
python -B nn4_stats.py --root phase8/results --check
~~~

The last command reads the extracted code and results. It compares the regenerated CSV and LaTeX subsection to the distributed files without replacing either. To write new outputs to a separate directory, use the following command.

~~~sh
python -B nn4_stats.py --root phase8/results --out regenerated
~~~

The script accepts the extracted archive directory or its results subdirectory. For the archive's full integrity and raw prediction verification, see REPLICATION.md in phase8-replication.zip and run verify8.py on a clean extraction before combine8.py. The present script checks the logical programs, metadata, edge labels, pooled matrices and contrasts relevant to these additional analyses. It does not load model weights or perform new inference.

## Checks

1. Independently enumerate the six nonconstant triples over t and w. Pair each triple with two t entries with each neighbor obtained by changing one t to w. Verify the six labels, changed coordinates and endpoints against the original scoring indices and all 17,064 rows of edges8.csv. These rows include overlapping descriptive subgroups.
2. Regenerate the first 48 programs in each of the three new batches and compare the generator metadata with 27 merged prediction files. Check all 864 program and edge combinations for a single changed assignment, a transition from counts (2,1) to (1,2) for t and w, an unchanged exit table and equal answers on all eight queries.
3. For each donor, compute the response to an edit at t minus that at w, averaging over the two previously unused digits. For each coordinate, average the two signed endpoint differences over both orientations and both edges. Check all 24 pooled three-by-three matrices and K values in matrix8.csv and the corresponding strict and weak comparisons in within8.csv. These cover three checkpoints, two orders, two recipient designs and two readouts.
4. Classify each rendering on its own, retain the pair of classifications and recompute K when deleting whole groups or seed batches. Results appear in nn4_stats.csv and the typeset subsection nn4_stats.tex.

## Reading the CSV

- model identifies q27 (Qwen3.8-27B), q4 (Qwen3-4B) or l8 (Llama-3.1-8B-Instruct). order is QP for exits first or PQ for packages first. receiver is F for fixed tables or M for the matched bijection. The same 144 programs contribute one version for each of three alphabets, giving n = 432 renderings per row.
- metric is pp for the difference in rates at which the inserted digit wins over the full vocabulary, in percentage points. logit uses the difference in the inserted-minus-correct digit logit margin, in logit units. The two metrics use identical renderings, edits and intervention sites.
- strict requires the diagonal effect to be strictly largest within all three rows. tied_no_reversal means that it is tied for largest in at least one row and never smaller. any_reversal means that it is smaller than another effect in at least one row. An effect tie need not be a token-logit tie. These three counts sum to n. A reversal takes precedence over a tie in a different row.
- Each column of the form A_other_B counts the same renderings classified as A under the row's metric and B under the other metric. For instance, tied_no_reversal_other_strict in a pp row counts winner ties that are strict under logit margins.
- all_9_zero is a subset of tied_no_reversal. pct_ties_among_failures divides the tied count by n minus strict and is blank if all renderings pass.
- K averages the two directional differences for m and z and excludes x. The omit_group and omit_seed columns contain the minimum and maximum of K after omitting one of 18 groups of eight programs or one of three batches of 48 programs, respectively. All retained programs have equal weight. The procedure preserves each program's three alphabets, all questions and both orders.
- On QP rows, QP_minus_PQ and the gap_omit columns give the full-sample order difference and its paired deletion ranges. The same omission is applied to both orders before taking each difference. PQ rows leave these redundant columns blank. The extrema measure sensitivity to these particular omissions. Only the main grouped bootstrap analysis produces confidence intervals.

The script uses unrounded values for comparisons. The CSV rounds mean contrasts and deletion bounds to six decimal places. The article and supplement use fewer displayed digits.
