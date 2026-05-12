"""End-to-end validation benchmarks for doebayesopt.

This module validates mechanics and expected optimizer behavior on a known
synthetic response surface. The synthetic oracle is not a biological claim; it
is a controlled test that checks whether the package can generate an initial
DOE and whether sequential BO can recover high-utility regions faster than
non-adaptive baselines under matched sample budgets.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .project import DOEProject, default_spri_project, GenericCandidateGenerator
from .generic import GenericCostAwareDOptimalDesign, GenericCostAwareGPSampler, GenericBotorchGPSurrogate
from .utility import ProjectUtilityScorer


@dataclass
class ValidationResult:
    summary: pd.DataFrame
    traces: pd.DataFrame
    initial_design: pd.DataFrame
    observed_bo: pd.DataFrame
    true_pool: pd.DataFrame


def synthetic_oracle(df: pd.DataFrame, noise_sd: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Synthetic nonlinear assay oracle with a known optimum region."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    optimum = {
        "n_beads": 7,
        "t_hom_s": 235,
        "V_PK_uL": 42,
        "V_water_uL": 420,
        "V_LB_uL": 520,
        "c_NaCl_M": 1.55,
        "r_bead": 1.75,
        "n_wash": 1,
        "t_dry_s": 140,
        "V_elute_uL": 65,
    }
    scale = {
        "n_beads": 2.5,
        "t_hom_s": 65,
        "V_PK_uL": 14,
        "V_water_uL": 260,
        "V_LB_uL": 260,
        "c_NaCl_M": 0.35,
        "r_bead": 0.28,
        "n_wash": 0.75,
        "t_dry_s": 115,
        "V_elute_uL": 24,
    }
    penalty = np.zeros(len(out), dtype=float)
    for col, opt in optimum.items():
        x = pd.to_numeric(out[col], errors="coerce").to_numpy(float)
        penalty += ((x - opt) / scale[col]) ** 2

    nacl = out["c_NaCl_M"].to_numpy(float)
    ratio = out["r_bead"].to_numpy(float)
    dry = out["t_dry_s"].to_numpy(float)
    pk = out["V_PK_uL"].to_numpy(float)
    hom = out["t_hom_s"].to_numpy(float)
    elute = out["V_elute_uL"].to_numpy(float)

    interaction_bonus = 1.2 * np.exp(-((nacl - 1.55) / 0.22) ** 2 - ((ratio - 1.75) / 0.18) ** 2)
    over_dry_penalty = 0.9 * np.maximum((dry - 350) / 250, 0) ** 2
    low_elute_penalty = 0.4 * np.maximum((45 - elute) / 35, 0) ** 2
    insufficient_lysis_penalty = 0.7 * np.maximum((120 - hom) / 90, 0) ** 2 + 0.5 * np.maximum((15 - pk) / 20, 0) ** 2
    latent_quality = 12.0 - 1.25 * penalty + 2.0 * interaction_bonus - over_dry_penalty - low_elute_penalty - insufficient_lysis_penalty
    latent_quality += rng.normal(0.0, noise_sd, size=len(out))

    out["yield_ng"] = np.exp(4.4 + 0.38 * latent_quality).clip(0, 50000)
    out["delta_ct"] = np.maximum(0, 4.0 - 0.25 * latent_quality + over_dry_penalty + low_elute_penalty)
    out["purity_260_230"] = np.clip(1.1 + 0.12 * latent_quality - 0.05 * over_dry_penalty, 0.2, 2.4)
    out["purity_260_280"] = np.clip(1.5 + 0.04 * latent_quality, 0.8, 2.2)
    out["fragment_integrity"] = np.clip(5.0 + 0.5 * latent_quality - 0.003 * np.maximum(hom - 240, 0), 0, 10)
    out["failed"] = (latent_quality < 2.0).astype(float)
    out["impurity_score"] = np.maximum(0, 5.0 - 0.4 * latent_quality + 0.5 * over_dry_penalty)
    return out


def score_oracle(project: DOEProject, df: pd.DataFrame, noise_sd: float = 0.0, seed: int = 0) -> pd.DataFrame:
    scored = synthetic_oracle(df, noise_sd=noise_sd, seed=seed)
    scored["utility"] = ProjectUtilityScorer(project).score(scored)
    return scored


def _best_true_utility(project: DOEProject, df: pd.DataFrame) -> float:
    return float(score_oracle(project, df, noise_sd=0.0)["utility"].max())


def _ofat_design(project: DOEProject, n: int) -> pd.DataFrame:
    base = {}
    for p in project.parameters:
        if p.kind == "categorical":
            base[p.name] = p.expected_optimal or (p.values[0] if p.values else None)
        else:
            base[p.name] = float(p.expected_optimal if p.expected_optimal is not None else (p.low + p.high) / 2)
    rows = []
    for p in project.parameters:
        if p.kind == "categorical":
            for v in p.values or []:
                r = dict(base); r[p.name] = v; rows.append(r)
        else:
            for val in np.linspace(float(p.low), float(p.high), 7):
                r = dict(base); r[p.name] = val; rows.append(r)
    gen = GenericCandidateGenerator(project)
    ofat = pd.DataFrame(rows)
    ofat = gen.apply_constraints(ofat)
    ofat = gen.add_cost_time(ofat)
    reps = int(np.ceil(n / max(1, len(ofat))))
    return pd.concat([ofat] * reps, ignore_index=True).iloc[:n].reset_index(drop=True)


def validate_initial_96(project: DOEProject | None = None, pool_size: int = 4096, seed: int = 123) -> pd.DataFrame:
    """Generate and validate a 96-sample initial DOE."""
    project = project or default_spri_project()
    project.batch_size = 96
    project.candidate_pool_size = pool_size
    project.random_state = seed
    pool = GenericCandidateGenerator(project).sample(pool_size, method="sobol")
    design = GenericCostAwareDOptimalDesign(
        project,
        n_select=96,
        random_state=seed,
        max_candidates_per_iteration=pool_size,
    ).fit_select(pool)
    checks = {
        "n_rows_is_96": len(design) == 96,
        "well_unique": design["well"].nunique() == len(design),
        "has_expected_utility": "expected_utility" in design,
        "all_costs_finite": np.isfinite(design["estimated_total_cost"]).all(),
        "volume_constraint_ok": bool((design.get("total_tube_volume_uL", 0) <= project.constraints.get("tube_capacity_uL", np.inf)).all()) if "total_tube_volume_uL" in design else True,
    }
    return pd.DataFrame({"check": list(checks), "passed": list(checks.values())})


def run_optimization_benchmark(
    seeds: list[int] | tuple[int, ...] = (101, 202, 303),
    generations: int = 3,
    batch_size: int = 48,
    pool_size: int = 2048,
    truth_pool_size: int = 10000,
    noise_sd: float = 0.05,
    backend: str = "auto",
) -> ValidationResult:
    """Benchmark BO against random/Sobol and one-factor-at-a-time baselines.

    Defaults use batch_size=48 to keep this validation fast. Set batch_size=96
    for a full-plate simulation.
    """
    summary_rows = []
    trace_rows = []
    initial_design_out = None
    observed_bo_out = None
    true_pool_out = None

    for seed in seeds:
        project = default_spri_project()
        project.random_state = seed
        project.batch_size = batch_size
        project.candidate_pool_size = pool_size
        project.n_exploratory = max(2, min(4, batch_size // 16))

        gen = GenericCandidateGenerator(project)
        truth_pool = score_oracle(project, gen.sample(truth_pool_size, method="sobol"), noise_sd=0.0)
        true_best = float(truth_pool["utility"].max())
        true_pool_out = truth_pool if true_pool_out is None else true_pool_out

        # BO starts with a D/I optimal initial batch.
        pool0 = gen.sample(pool_size, method="sobol")
        first = GenericCostAwareDOptimalDesign(project, n_select=batch_size, random_state=seed, max_candidates_per_iteration=pool_size).fit_select(pool0)
        obs = score_oracle(project, first, noise_sd=noise_sd, seed=seed)
        initial_design_out = first if initial_design_out is None else initial_design_out
        bo_best_trace = [float(score_oracle(project, obs, noise_sd=0.0)["utility"].max())]
        observed = obs.copy()

        for g in range(1, generations):
            pool = gen.sample(pool_size, method="sobol")
            surrogate = GenericBotorchGPSurrogate(project, backend=backend, random_state=seed + g)
            sampler = GenericCostAwareGPSampler(project, batch_size=batch_size, n_exploratory=project.n_exploratory, random_state=seed + g, surrogate=surrogate)
            nxt = sampler.fit_select(observed, pool, utility_col="utility")
            nxt_obs = score_oracle(project, nxt, noise_sd=noise_sd, seed=seed + g)
            observed = pd.concat([observed, nxt_obs], ignore_index=True)
            bo_best_trace.append(float(score_oracle(project, observed, noise_sd=0.0)["utility"].max()))
        observed_bo_out = observed if observed_bo_out is None else observed_bo_out

        # Non-adaptive random/Sobol baseline.
        total_n = generations * batch_size
        random_candidates = gen.sample(max(pool_size, total_n), method="sobol").sample(n=total_n, random_state=seed).reset_index(drop=True)
        random_trace = []
        for g in range(generations):
            random_trace.append(_best_true_utility(project, random_candidates.iloc[: batch_size * (g + 1)]))

        # OFAT baseline.
        ofat_candidates = _ofat_design(project, total_n)
        ofat_trace = []
        for g in range(generations):
            ofat_trace.append(_best_true_utility(project, ofat_candidates.iloc[: batch_size * (g + 1)]))

        for g in range(generations):
            trace_rows.extend([
                {"seed": seed, "generation": g, "method": "BO", "best_utility": bo_best_trace[g], "regret": true_best - bo_best_trace[g]},
                {"seed": seed, "generation": g, "method": "random", "best_utility": random_trace[g], "regret": true_best - random_trace[g]},
                {"seed": seed, "generation": g, "method": "OFAT", "best_utility": ofat_trace[g], "regret": true_best - ofat_trace[g]},
            ])
        summary_rows.extend([
            {"seed": seed, "method": "BO", "final_best_utility": bo_best_trace[-1], "final_regret": true_best - bo_best_trace[-1], "normalized_regret": (true_best - bo_best_trace[-1]) / (abs(true_best) + 1e-8)},
            {"seed": seed, "method": "random", "final_best_utility": random_trace[-1], "final_regret": true_best - random_trace[-1], "normalized_regret": (true_best - random_trace[-1]) / (abs(true_best) + 1e-8)},
            {"seed": seed, "method": "OFAT", "final_best_utility": ofat_trace[-1], "final_regret": true_best - ofat_trace[-1], "normalized_regret": (true_best - ofat_trace[-1]) / (abs(true_best) + 1e-8)},
        ])

    summary = pd.DataFrame(summary_rows)
    traces = pd.DataFrame(trace_rows)
    return ValidationResult(summary=summary, traces=traces, initial_design=initial_design_out, observed_bo=observed_bo_out, true_pool=true_pool_out)
