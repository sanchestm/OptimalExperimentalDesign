from __future__ import annotations

import warnings

import pandas as pd

from .bo import BotorchGPSurrogate
from .candidates import ProtocolSpace


def create_ax_tracking_experiment():
    """Create an optional Ax experiment for logging/tracking only."""
    try:
        from ax.service.ax_client import AxClient
        from ax.service.utils.instantiation import ObjectiveProperties
    except Exception:
        warnings.warn("ax-platform is not installed.")
        return None

    ax = AxClient()
    ax.create_experiment(
        name="doebayesopt_diy_spri_optimization",
        parameters=[
            {"name": "n_beads", "type": "range", "bounds": [0, 10], "value_type": "int"},
            {"name": "t_hom_s", "type": "range", "bounds": [30.0, 300.0]},
            {"name": "V_PK_uL", "type": "range", "bounds": [0.0, 50.0]},
            {"name": "V_water_uL", "type": "range", "bounds": [0.0, 1500.0]},
            {"name": "V_LB_uL", "type": "range", "bounds": [0.0, 1500.0]},
            {"name": "c_NaCl_M", "type": "range", "bounds": [0.0, 2.5]},
            {"name": "r_bead", "type": "range", "bounds": [0.4, 2.2]},
            {"name": "n_wash", "type": "choice", "values": [0, 1, 2, 3], "value_type": "int"},
            {"name": "t_dry_s", "type": "range", "bounds": [0.0, 600.0]},
            {"name": "elution_buffer", "type": "choice", "values": ["Water", "EB"]},
            {"name": "V_elute_uL", "type": "range", "bounds": [20.0, 100.0]},
        ],
        objectives={"utility": ObjectiveProperties(minimize=False)},
    )
    return ax


def optuna_refine_candidate(
    surrogate: BotorchGPSurrogate,
    space: ProtocolSpace,
    n_trials: int = 500,
    alpha_cost: float = 0.75,
    seed: int = 99,
) -> pd.DataFrame | None:
    """Optional surrogate-based refinement of one high-scoring candidate."""
    try:
        import optuna
    except Exception:
        warnings.warn("optuna is not installed.")
        return None

    b = space.bounds
    c = space.constants

    def build(params: dict) -> pd.DataFrame:
        n_beads = int(params["n_beads"])
        bead_disp = n_beads * c.steel_bead_displacement_uL
        total_lysis = params["V_PK_uL"] + params["V_water_uL"] + params["V_LB_uL"]
        total_tube = c.tissue_equiv_uL + bead_disp + total_lysis
        df = pd.DataFrame([{**params, "protocol_class": "candidate", "bead_type": "DIY_SPRI", "bead_displacement_uL": bead_disp, "total_lysis_uL": total_lysis, "total_tube_volume_uL": total_tube}])
        return space.add_cost_time(df)

    def objective(trial):
        n_beads = trial.suggest_int("n_beads", b.n_beads_min, b.n_beads_max)
        V_PK = trial.suggest_float("V_PK_uL", b.v_pk_min_uL, b.v_pk_max_uL)
        V_water = trial.suggest_float("V_water_uL", b.v_water_min_uL, b.v_water_max_uL)
        max_liq = float(space.max_liquid_volume(pd.Series([n_beads]).to_numpy())[0])
        max_lb = max(0.0, max_liq - V_PK - V_water)
        params = {
            "n_beads": n_beads,
            "t_hom_s": trial.suggest_float("t_hom_s", b.t_hom_min_s, b.t_hom_max_s),
            "V_PK_uL": V_PK,
            "V_water_uL": V_water,
            "V_LB_uL": trial.suggest_float("V_LB_uL", b.v_lb_min_uL, max_lb),
            "c_NaCl_M": trial.suggest_float("c_NaCl_M", b.c_nacl_min_M, b.c_nacl_max_M),
            "r_bead": trial.suggest_float("r_bead", b.r_bead_min, b.r_bead_max),
            "n_wash": trial.suggest_categorical("n_wash", list(b.n_wash_values)),
            "t_dry_s": trial.suggest_float("t_dry_s", b.t_dry_min_s, b.t_dry_max_s),
            "elution_buffer": trial.suggest_categorical("elution_buffer", list(b.elution_buffers)),
            "V_elute_uL": trial.suggest_float("V_elute_uL", b.v_elute_min_uL, b.v_elute_max_uL),
        }
        df = build(params)
        if float(df["total_tube_volume_uL"].iloc[0]) > c.tube_capacity_uL:
            return -1e12
        mean = surrogate.predict(df, return_std=False)[0]
        cost = max(float(df["estimated_total_cost"].iloc[0]), 1e-8)
        return float(mean / (cost**alpha_cost))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    out = build(study.best_trial.params)
    out["optuna_surrogate_score"] = study.best_value
    return out
