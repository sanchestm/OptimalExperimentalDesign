from __future__ import annotations

import argparse
import pandas as pd

from .bo import CostAwareGPSampler
from .candidates import ProtocolSpace
from .doe import CostAwareDOptimalDesign
from .utility import UtilityScorer


def first96_main() -> None:
    parser = argparse.ArgumentParser(description="Generate first 96-well SPRI DOE design.")
    parser.add_argument("--n-pool", type=int, default=100_000)
    parser.add_argument("--method", choices=["sobol", "lhs", "random"], default="sobol")
    parser.add_argument("--out", default="first_96_design.csv")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    space = ProtocolSpace(random_state=args.seed)
    pool = space.sample(args.n_pool, method=args.method)
    design = CostAwareDOptimalDesign(random_state=args.seed).fit_select(pool)
    design.to_csv(args.out, index=False)
    print(f"Wrote {len(design)} protocols to {args.out}")


def next96_main() -> None:
    parser = argparse.ArgumentParser(description="Generate next 96-sample BO batch.")
    parser.add_argument("observed_csv")
    parser.add_argument("--n-pool", type=int, default=100_000)
    parser.add_argument("--method", choices=["sobol", "lhs", "random"], default="sobol")
    parser.add_argument("--out", default="next_96_batch.csv")
    parser.add_argument("--seed", type=int, default=456)
    parser.add_argument("--utility-col", default="utility")
    args = parser.parse_args()

    observed = pd.read_csv(args.observed_csv)
    if args.utility_col not in observed.columns:
        observed[args.utility_col] = UtilityScorer().score(observed)

    space = ProtocolSpace(random_state=args.seed)
    pool = space.sample(args.n_pool, method=args.method)
    batch = CostAwareGPSampler(random_state=args.seed).fit_select(
        observed, pool, utility_col=args.utility_col
    )
    batch.to_csv(args.out, index=False)
    print(f"Wrote {len(batch)} protocols to {args.out}")
