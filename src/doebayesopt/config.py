from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ProtocolBounds:
    """Boundaries for the DIY SPRI optimization space."""

    n_beads_min: int = 0
    n_beads_max: int = 10
    t_hom_min_s: float = 30.0
    t_hom_max_s: float = 300.0
    v_pk_min_uL: float = 0.0
    v_pk_max_uL: float = 50.0
    v_water_min_uL: float = 0.0
    v_water_max_uL: float = 1500.0
    v_lb_min_uL: float = 0.0

    c_nacl_min_M: float = 0.0
    c_nacl_max_M: float = 2.5
    r_bead_min: float = 0.4
    r_bead_max: float = 2.2
    n_wash_values: Tuple[int, ...] = (0, 1, 2, 3)
    t_dry_min_s: float = 0.0
    t_dry_max_s: float = 600.0
    elution_buffers: Tuple[str, ...] = ("Water", "EB")
    v_elute_min_uL: float = 20.0
    v_elute_max_uL: float = 100.0


@dataclass(frozen=True)
class ProtocolConstants:
    """Physical and cost constants. Replace placeholders with measured lab values."""

    tube_capacity_uL: float = 1500.0
    tissue_equiv_uL: float = 100.0
    steel_bead_displacement_uL: float = 12.0

    base_consumable_cost: float = 0.05
    proteinaseK_cost_per_uL: float = 0.005
    diy_bead_cost_per_ratio_unit: float = 0.04
    ethanol_wash_cost: float = 0.01
    misc_cost: float = 0.05
    labor_cost_per_min: float = 0.20

    base_time_min: float = 2.0
    time_per_wash_min: float = 1.0


NUMERIC_PROTOCOL_COLUMNS = [
    "n_beads",
    "t_hom_s",
    "V_PK_uL",
    "V_water_uL",
    "V_LB_uL",
    "total_lysis_uL",
    "c_NaCl_M",
    "r_bead",
    "n_wash",
    "t_dry_s",
    "V_elute_uL",
]

CATEGORICAL_PROTOCOL_COLUMNS = ["elution_buffer"]

PROTOCOL_COLUMNS = NUMERIC_PROTOCOL_COLUMNS + CATEGORICAL_PROTOCOL_COLUMNS
