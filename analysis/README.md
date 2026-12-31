# Reproducing the query-rotation results

This archive contains the article-specific analysis. Keep phase7-replication.zip and phase8-replication.zip next to the extracted files in a fresh directory. Extract the contents of the latter into the subdirectory phase8. Use Python 3.12, NumPy 2.3.5 and ReportLab 4.4.9 with the bundled Vera fonts. Run these commands in order from the analysis directory, with Python assertions enabled.

~~~sh
cd phase8
python -B verify8.py
python -B combine8.py
cd ..
python -B gen_rotation_supp.py --old phase7-replication.zip --new phase8-replication.zip --check
python -B margin_check.py --root phase8/results --check
python -B nn4_stats.py --root phase8/results --check
python -X utf8 -B tables4.py phase8/results
python -B figures4.py phase8/results
~~~

The first command in phase8 checks the complete prediction archive in an isolated working directory and leaves the extracted files unchanged. See REPLICATION.md inside the archive for details. The next command reconstructs merged prediction arrays in the extracted directory for the margin analysis. Keep the original ZIPs unchanged.

The three checks in the analysis directory compare Supplementary Sections S1 and S2 (rotation-supp.tex, nn4_stats.tex and margin-supp.tex) and their derived CSVs against regenerated results. The donor-margin, tie and omission analyses are exploratory. See nn4_stats_README.md for the paired classifications, audit and deletion checks. The tabulation script prints the LaTeX for Tables 3, 4 and 5, also in main-tables.tex. The plotting script creates Figures 1, 2 and 3 in figures/. Figure 1 shows the design. Figures 2 and 3 use the archived summaries. Figure 4 and the older supplementary figures are supplied with the corresponding LaTeX sources.

The fixed and matched recipient designs share the same 144 new programs. The three alphabets are paired renderings. The six single-question contrasts and the six rotation contrasts in each design form separate families of confidence intervals. Consult the article and the archived protocol for the precise denominators and inference units.

All these steps run on CPU from saved predictions. Regenerating model predictions is a separate operation requiring access to the model weights and supported hardware. For earlier analyses use the instructions inside replication.zip and phase7-replication.zip.
