from __future__ import annotations

import pandas as pd

from .features import make_96_well_positions


def make_validation_plan(
    pareto_protocols: pd.DataFrame,
    n_top_protocols: int = 8,
    validation_replicates_per_protocol: int = 3,
    n_agencourt: int = 6,
    n_ampure: int = 4,
    n_negative_controls: int = 6,
) -> pd.DataFrame:
    """Post-optimization validation and benchmarking plan."""
    rows = []
    top = pareto_protocols.head(n_top_protocols).copy()
    for _, row in top.iterrows():
        for _ in range(validation_replicates_per_protocol):
            r = row.copy()
            r["validation_role"] = "optimized_protocol_validation"
            rows.append(r)

    def add_control(role: str, n: int) -> None:
        for _ in range(n):
            rows.append(pd.Series({"protocol_class": "validation_control", "validation_role": role}))

    add_control("full_Agencourt_protocol", n_agencourt)
    add_control("AMPure_benchmark", n_ampure)
    add_control("negative_blank_or_impurity_control", n_negative_controls)

    plan = pd.DataFrame(rows).reset_index(drop=True)
    n_wells = min(len(plan), 96)
    plan.loc[: n_wells - 1, "well"] = make_96_well_positions(n_wells)
    return plan
