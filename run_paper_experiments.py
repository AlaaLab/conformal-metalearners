"""Runs the experiments behind Figures 4-5 and Table 3 of the paper; raw results are pickled in results/.

usage: python run_paper_experiments.py {A,B,sweepA,sweepB,IHDP,NLSM} {cm,wcp} [first last]
"""
import os, sys, pickle
import numpy as np

from data.datasets import generate_data, IHDP_data, NLSM_data
from models.metalearners import conformal_metalearner_experiment, run

ALPHAS = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
GAMMA  = {"A": 1, "B": 0}


def run_group(dataset, alpha, group, data_model):
    if group == "cm":
        return {m: run(dataset, conformal_metalearner_experiment, metalearner=m, alpha=alpha, test_frac=0.1)
                for m in ["DR", "IPW", "X"]}
    from models.wcp import naive, exact_nested, inexact_nested
    return {name: run(dataset, wcp, alpha=alpha, test_frac=0.1, data_model=data_model)
            for name, wcp in [("Naive", naive), ("Exact", exact_nested), ("Inexact", inexact_nested)]}


if __name__ == "__main__":
    job, group  = sys.argv[1], sys.argv[2]
    first, last = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, None)
    np.random.seed(2023)
    if group == "wcp":
        from rpy2 import robjects
        robjects.r(f"set.seed({2023 + first})")

    if job in ["A", "B"]:
        data = generate_data(n=1000, d=10, gamma=GAMMA[job], alpha=0.1, nexps=100)
        out  = run_group(data[first:last], 0.1, group, "synthetic")
        out["oracle_width"] = data[0]["width"].loc[0]
    elif job in ["sweepA", "sweepB"]:
        data = generate_data(n=1000, d=10, gamma=GAMMA[job[-1]], alpha=0.1, nexps=50)[first:last]
        out  = {alpha: run_group(data, alpha, group, "synthetic") for alpha in ALPHAS}
    elif job == "IHDP":
        train, test = IHDP_data()
        out  = run_group((train[first:last], test[first:last]), 0.1, group, "real")
    elif job == "NLSM":
        out  = run_group(NLSM_data()[first:last], 0.1, group, "real")

    os.makedirs("results", exist_ok=True)
    with open(f"results/{job}_{group}_{first}_{last}.pkl", "wb") as f:
        pickle.dump(out, f)
