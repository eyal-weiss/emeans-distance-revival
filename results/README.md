# Raw results

- **`runs.jsonl.gz`:** one JSON record per run, covering every experiment of version 1 of the paper (the main grid and Amendments 1–3).
  - Fields include: dataset, k, seed, initialization (`init`), epochs (`T`), arm, test/train MSE, imbalance, tail error, splits, protections, candidates, the histogram of δ_j/MSE-hat (`ratio_hist`, bins `distance_revival.RATIO_BINS`), wall time and host.
  - The utility-estimate arm (`arm=exact`) appears in three versions: untagged (original), `impl=exact_v2` (Amendment 2) and `impl=exact_v3` (Amendment 3, used in the paper). `analyze.py` keeps only the latest automatically.
- **`amend4.jsonl.gz`:** the 560 runs of the protocol's fourth amendment, used by version 2 of the paper (`exp` is `Z1`
  or `Z2`; the same fields).
- **`timing.jsonl`:** the controlled, counterbalanced overhead timings (Section 5.6).
- **`diag/*.json.gz`:** the bound-versus-estimate diagnostic logs (Section 5.7).
- **`gpu/`:** the GPU validation, added after the paper (see the README's GPU section):
  - `runs.jsonl.gz`: 450 runs of the released GPU classes (deterministic mode) and of the libraries;
  - `runs_reference.jsonl.gz`: the same jobs with the first versions in `experiments/gpu/reference` (identical test errors and decisions);
  - `timing.jsonl` and `timing_reference.jsonl`: wall time per fit (6 seeds, non-deterministic mode, shared GPU);
  - `cpu_ref.json`: the paper's CPU numbers for the same configurations; `summary.txt`: the output of `experiments/gpu/analyze.py`.
  - The `cent_sha` field is a per-process hash of the centres, comparable only within one run of `validate.py`.

To regenerate the tables and numbers of version 1 of the paper:

    mkdir -p all/runs && gunzip -c results/runs.jsonl.gz > all/runs/results.jsonl
    DISTANCE_REVIVAL_TIMING=results/timing.jsonl DISTANCE_REVIVAL_DIAG=results/diag/msd_z_k4096_T10_s0.json.gz \
        python experiments/analyze.py all paper_out

For version 2, add the fourth amendment's records as a second subfolder before running `analyze.py`, then write the
table of the added seeds:

    mkdir -p all/amend4 && gunzip -c results/amend4.jsonl.gz > all/amend4/results.jsonl
    DISTANCE_REVIVAL_TIMING=results/timing.jsonl DISTANCE_REVIVAL_DIAG=results/diag/msd_z_k4096_T10_s0.json.gz \
        python experiments/analyze.py all paper_out
    python experiments/amend4_table.py all paper_out
