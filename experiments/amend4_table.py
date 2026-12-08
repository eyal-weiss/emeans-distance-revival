"""Table of the protocol's fourth amendment (version 2 of the paper): the configurations it extended, tested on the
20 added seeds (10-29) alone, at two passes.

python amend4_table.py RESULTS_DIR PAPER_DIR
  RESULTS_DIR: as for analyze.py (one subfolder per records file, each holding results.jsonl), with the fourth
               amendment's records (results/amend4.jsonl.gz, unpacked) among them
  writes PAPER_DIR/tables/amend4_new.tex

Delta: median over the added seeds of the per-seed relative change of the test MSE, in %. W/T/L: wins, ties
(relative difference below 1e-4) and losses of the distance-aware rule. p: two-sided Wilcoxon signed-rank test on the
added seeds, multiplied by the size of the held-out family (272; a Bonferroni bound, more conservative than Holm's),
capped at 1.
"""
import glob
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

from scipy.stats import wilcoxon

FAMILY = 272
NAMES = {"kdd_z": "KDD Cup 99", "census_z": "Census 1990", "msd_z": "YearPredictionMSD", "geonames": "GeoNames",
         "power_z": "Household power", "shuttle_z": "Shuttle"}
CELLS = [("power_z", 256, "random"), ("power_z", 1024, "random"), ("shuttle_z", 256, "random"),
         ("shuttle_z", 1024, "random"), ("kdd_z", 1024, "kmpp"), ("census_z", 1024, "kmpp"),
         ("msd_z", 1024, "kmpp"), ("geonames", 1024, "kmpp")]


def load(results_dir):
    """(arm, dataset, k, init, T) -> seed -> record, for the e-means arms other than the utility estimate."""
    em = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(results_dir, "*", "results.jsonl"))):
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") == "lloyd" or r.get("arm") == "exact":
                continue
            em[(r["arm"], r["dataset"], r["k"], r["init"], r["T"])][r["seed"]] = r
    return em


def pct(x, d=1):
    return f"{x:+.{d}f}".replace("-", "$-$") + r"\%"


def rel(a, b):
    seeds = sorted(set(a) & set(b))
    return st.median(100 * (a[s]["test_mse"] / b[s]["test_mse"] - 1) for s in seeds), len(seeds)


def wtl(a, b):
    seeds = sorted(set(a) & set(b))
    w = sum(a[s]["test_mse"] < b[s]["test_mse"] * (1 - 1e-4) for s in seeds)
    l = sum(a[s]["test_mse"] > b[s]["test_mse"] * (1 + 1e-4) for s in seeds)
    return f"{w}/{len(seeds) - w - l}/{l}"


def pval(a, b, seeds):
    return float(wilcoxon([a[s]["test_mse"] for s in seeds], [b[s]["test_mse"] for s in seeds],
                          zero_method="wilcox").pvalue)


def pfmt(p):
    """Below 1e-3: the smallest power of ten above p (5.2e-4 -> <10^{-3})."""
    p = min(1.0, p)
    return "$<10^{%d}$" % (math.floor(math.log10(p)) + 1) if p < 1e-3 else f"{p:.3f}"


def main(results_dir, paper_dir):
    em = load(results_dir)
    rows, prev = [], None
    for ds, k, init in CELLS:
        near, cnt, off = (em[(a, ds, k, init, 2)] for a in ("near", "count", "off"))
        seeds = sorted(s for s in set(near) & set(cnt) & set(off) if 10 <= s <= 29)
        assert len(seeds) == 20, (ds, k, init, len(seeds))
        nn = {s: near[s] for s in seeds}
        xc, n = rel(nn, cnt)
        xo, _ = rel(nn, off)
        pc, po = pval(near, cnt, seeds) * FAMILY, pval(near, off, seeds) * FAMILY
        name = NAMES[ds] + (" (k-means++)" if init == "kmpp" else "")
        rows.append(f"{name if name != prev else ''} & {k} & {n} & {pct(xc)} & {wtl(nn, cnt)} & {pfmt(pc)} & "
                    f"{pct(xo)} & {wtl(nn, off)} & {pfmt(po)}\\\\")
        prev = name
    os.makedirs(os.path.join(paper_dir, "tables"), exist_ok=True)
    with open(os.path.join(paper_dir, "tables", "amend4_new.tex"), "w", encoding="utf-8") as f:
        f.write("{\\tablefont\\setlength{\\tabcolsep}{4pt}%\n\\begin{tabular}{lcccccccc}\n\\toprule\n"
                " & & & \\multicolumn{3}{c}{\\Dist{} vs.\\ \\Count} & \\multicolumn{3}{c}{\\Dist{} vs.\\ \\Off}\\\\ "
                "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n"
                "Dataset & $k$ & Seeds & $\\Delta$ & W/T/L & $p$ & $\\Delta$ & W/T/L & $p$\\\\\n\\midrule\n"
                + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
