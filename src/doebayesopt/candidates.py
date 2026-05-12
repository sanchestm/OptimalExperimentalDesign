from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .config import ProtocolBounds, ProtocolConstants


@dataclass
class ProtocolSpace:
    """Constrained candidate generator for DIY SPRI optimization protocols."""

    bounds: ProtocolBounds = field(default_factory=ProtocolBounds)
    constants: ProtocolConstants = field(default_factory=ProtocolConstants)
    random_state: int = 123

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.random_state)

    def max_liquid_volume(self, n_beads: np.ndarray) -> np.ndarray:
        c = self.constants
        return c.tube_capacity_uL - c.tissue_equiv_uL - n_beads * c.steel_bead_displacement_uL

    def sample(
        self,
        n: int = 100_000,
        method: Literal["sobol", "lhs", "random"] = "sobol",
        min_total_lysis_uL: float = 250.0,
    ) -> pd.DataFrame:
        """Generate feasible candidate protocols under the 1.5 mL volume constraint."""
        b = self.bounds
        d = 11
        if method == "sobol":
            sampler = qmc.Sobol(d=d, scramble=True, seed=int(self.rng.integers(1, 1_000_000)))
            m = int(np.ceil(np.log2(n)))
            U = sampler.random_base2(m=m)[:n]
        elif method == "lhs":
            sampler = qmc.LatinHypercube(d=d, seed=int(self.rng.integers(1, 1_000_000)))
            U = sampler.random(n)
        elif method == "random":
            U = self.rng.random((n, d))
        else:
            raise ValueError(f"Unknown candidate generation method: {method}")

        n_beads = np.floor(U[:, 0] * (b.n_beads_max - b.n_beads_min + 1)).astype(int)
        n_beads = np.clip(n_beads, b.n_beads_min, b.n_beads_max)
        max_liq = self.max_liquid_volume(n_beads)
        ok = max_liq >= min_total_lysis_uL
        U, n_beads, max_liq = U[ok], n_beads[ok], max_liq[ok]

        t_hom_s = b.t_hom_min_s + U[:, 1] * (b.t_hom_max_s - b.t_hom_min_s)
        total_lysis_uL = min_total_lysis_uL + U[:, 2] * (max_liq - min_total_lysis_uL)
        V_PK_uL = b.v_pk_min_uL + U[:, 3] * (b.v_pk_max_uL - b.v_pk_min_uL)
        V_PK_uL = np.minimum(V_PK_uL, 0.25 * total_lysis_uL)

        remaining = total_lysis_uL - V_PK_uL
        V_LB_uL = remaining * U[:, 4]
        V_water_uL = remaining - V_LB_uL
        V_water_uL = np.clip(V_water_uL, b.v_water_min_uL, b.v_water_max_uL)

        c_NaCl_M = b.c_nacl_min_M + U[:, 5] * (b.c_nacl_max_M - b.c_nacl_min_M)
        r_bead = b.r_bead_min + U[:, 6] * (b.r_bead_max - b.r_bead_min)
        wash_idx = np.floor(U[:, 7] * len(b.n_wash_values)).astype(int)
        wash_idx = np.clip(wash_idx, 0, len(b.n_wash_values) - 1)
        n_wash = np.array(b.n_wash_values)[wash_idx]
        t_dry_s = b.t_dry_min_s + U[:, 8] * (b.t_dry_max_s - b.t_dry_min_s)
        elution_buffer = np.array(b.elution_buffers)[(U[:, 9] > 0.5).astype(int)]
        V_elute_uL = b.v_elute_min_uL + U[:, 10] * (b.v_elute_max_uL - b.v_elute_min_uL)

        c = self.constants
        bead_disp = n_beads * c.steel_bead_displacement_uL
        total_tube = c.tissue_equiv_uL + bead_disp + V_PK_uL + V_water_uL + V_LB_uL

        df = pd.DataFrame(
            {
                "protocol_class": "candidate",
                "bead_type": "DIY_SPRI",
                "n_beads": n_beads,
                "t_hom_s": t_hom_s,
                "V_PK_uL": V_PK_uL,
                "V_water_uL": V_water_uL,
                "V_LB_uL": V_LB_uL,
                "total_lysis_uL": total_lysis_uL,
                "bead_displacement_uL": bead_disp,
                "total_tube_volume_uL": total_tube,
                "c_NaCl_M": c_NaCl_M,
                "r_bead": r_bead,
                "n_wash": n_wash,
                "t_dry_s": t_dry_s,
                "elution_buffer": elution_buffer,
                "V_elute_uL": V_elute_uL,
            }
        )
        df = df[df["total_tube_volume_uL"] <= c.tube_capacity_uL].copy()
        return self.add_cost_time(df).reset_index(drop=True)

    def add_cost_time(self, df: pd.DataFrame) -> pd.DataFrame:
        """Estimate per-protocol reagent cost, time, and total cost."""
        c = self.constants
        out = df.copy()
        reagent = (
            c.base_consumable_cost
            + c.proteinaseK_cost_per_uL * out["V_PK_uL"].astype(float)
            + c.diy_bead_cost_per_ratio_unit * out["r_bead"].astype(float)
            + c.ethanol_wash_cost * out["n_wash"].astype(float)
            + c.misc_cost
        )
        time = (
            c.base_time_min
            + out["t_hom_s"].astype(float) / 60.0
            + c.time_per_wash_min * out["n_wash"].astype(float)
            + out["t_dry_s"].astype(float) / 60.0
        )
        out["estimated_reagent_cost"] = reagent
        out["estimated_time_min"] = time
        out["estimated_total_cost"] = reagent + c.labor_cost_per_min * time
        return out
