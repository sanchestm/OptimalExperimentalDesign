"""Synthetic misspecification benchmarks for doebayesopt.

These benchmarks intentionally use synthetic assay generators that are *not* the
same functional family as the GP surrogate used by Bayesian optimization. The
purpose is to test whether the optimization loop is useful when the real wet-lab
response surface is only partially captured by the surrogate model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .project import DOEProject, default_spri_project, GenericCandidateGenerator
from .generic import GenericCostAwareDOptimalDesign, GenericCostAwareGPSampler, GenericBotorchGPSurrogate
from .utility import ProjectUtilityScorer


SCENARIOS = (
    "smooth_mild_misspecification",
    "strong_interaction_ridge",
    "threshold_discontinuous",
    "rugged_multimodal",
)


@dataclass
class MisspecificationBenchmarkResult:
    summary: pd.DataFrame
    traces: pd.DataFrame
    sampled: pd.DataFrame
    true_pool: pd.DataFrame


def _to_num(df: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(df[col], errors="coerce").to_numpy(float)


def _standardized_penalty(df: pd.DataFrame, optimum: dict[str, float], scale: dict[str, float]) -> np.ndarray:
    penalty = np.zeros(len(df), dtype=float)
    for col, opt in optimum.items():
        x = _to_num(df, col)
        penalty += ((x - opt) / scale[col]) ** 2
    return penalty


def latent_quality(df: pd.DataFrame, scenario: str) -> np.ndarray:
    """Return noiseless latent quality for a scenario.

    Higher is better. These functions include nonlinearities not represented by
    the package's staged linear model and not exactly matched by the GP kernel.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIOS}")

    n_beads = _to_num(df, "n_beads")
    t_hom = _to_num(df, "t_hom_s")
    v_pk = _to_num(df, "V_PK_uL")
    v_water = _to_num(df, "V_water_uL")
    v_lb = _to_num(df, "V_LB_uL")
    nacl = _to_num(df, "c_NaCl_M")
    ratio = _to_num(df, "r_bead")
    n_wash = _to_num(df, "n_wash")
    dry = _to_num(df, "t_dry_s")
    elute = _to_num(df, "V_elute_uL")
    eb = df.get("elution_buffer", pd.Series(["EB"] * len(df))).astype(str).eq("EB").to_numpy(float)

    if scenario == "smooth_mild_misspecification":
        opt = {
            "n_beads": 5.5, "t_hom_s": 165, "V_PK_uL": 28, "V_water_uL": 360,
            "V_LB_uL": 650, "c_NaCl_M": 0.9, "r_bead": 1.25, "n_wash": 2,
            "t_dry_s": 190, "V_elute_uL": 55,
        }
        scale = {
            "n_beads": 3.0, "t_hom_s": 90, "V_PK_uL": 18, "V_water_uL": 420,
            "V_LB_uL": 420, "c_NaCl_M": 0.55, "r_bead": 0.55, "n_wash": 1.2,
            "t_dry_s": 180, "V_elute_uL": 35,
        }
        penalty = _standardized_penalty(df, opt, scale)
        # smooth nonlinearities, but no pathological discontinuities
        synergy = 0.7 * np.exp(-((nacl - 0.9) / 0.45) ** 2 - ((ratio - 1.25) / 0.35) ** 2)
        mild_saturation = 0.45 * np.log1p(v_pk) - 0.08 * np.sqrt(np.maximum(dry, 0))
        q = 10.5 - 0.9 * penalty + synergy + 0.05 * mild_saturation + 0.3 * eb

    elif scenario == "strong_interaction_ridge":
        opt = {
            "n_beads": 6, "t_hom_s": 210, "V_PK_uL": 35, "V_water_uL": 300,
            "V_LB_uL": 700, "n_wash": 1.5, "t_dry_s": 150, "V_elute_uL": 60,
        }
        scale = {
            "n_beads": 3.0, "t_hom_s": 80, "V_PK_uL": 18, "V_water_uL": 360,
            "V_LB_uL": 360, "n_wash": 1.3, "t_dry_s": 150, "V_elute_uL": 35,
        }
        penalty = _standardized_penalty(df, opt, scale)
        # The optimum is a curved ridge: bead_ratio should increase with NaCl.
        ridge_center = 0.65 + 0.72 * nacl
        ridge = np.exp(-((ratio - ridge_center) / 0.18) ** 2) * np.exp(-((nacl - 1.35) / 0.65) ** 2)
        wash_penalty = 0.65 * np.abs(n_wash - 1.0)
        q = 8.5 - 0.75 * penalty + 4.5 * ridge - wash_penalty + 0.2 * eb

    elif scenario == "threshold_discontinuous":
        opt = {
            "n_beads": 4.5, "t_hom_s": 135, "V_PK_uL": 20, "V_water_uL": 450,
            "V_LB_uL": 520, "c_NaCl_M": 1.1, "r_bead": 1.35, "n_wash": 2,
            "t_dry_s": 130, "V_elute_uL": 70,
        }
        scale = {
            "n_beads": 2.8, "t_hom_s": 75, "V_PK_uL": 16, "V_water_uL": 380,
            "V_LB_uL": 380, "c_NaCl_M": 0.45, "r_bead": 0.45, "n_wash": 1.0,
            "t_dry_s": 140, "V_elute_uL": 30,
        }
        penalty = _standardized_penalty(df, opt, scale)
        # hard failures and plateaus create model misspecification for smooth surrogates
        too_low_salt = nacl < 0.45
        too_low_ratio = ratio < 0.85
        too_dry = dry > 360
        not_enough_wash = n_wash < 1
        plateau = 1.5 * ((nacl > 0.85) & (nacl < 1.55) & (ratio > 1.05) & (ratio < 1.75)).astype(float)
        threshold_penalty = 4.0 * too_low_salt + 3.5 * too_low_ratio + 3.0 * too_dry + 2.0 * not_enough_wash
        q = 9.5 - 0.70 * penalty + plateau - threshold_penalty + 0.3 * eb

    else:  # rugged_multimodal
        # Four local optima with sinusoidal ripple and one global basin.
        centers = [
            dict(nacl=0.65, ratio=1.05, hom=105, dry=90, pk=18, amp=2.2),
            dict(nacl=1.45, ratio=1.70, hom=230, dry=150, pk=38, amp=4.4),  # global
            dict(nacl=1.95, ratio=0.95, hom=175, dry=300, pk=28, amp=2.8),
            dict(nacl=0.95, ratio=2.05, hom=260, dry=70, pk=45, amp=3.0),
        ]
        q = np.full(len(df), 3.0)
        for c in centers:
            basin = np.exp(-((nacl - c["nacl"]) / 0.22) ** 2 - ((ratio - c["ratio"]) / 0.18) ** 2)
            basin *= np.exp(-((t_hom - c["hom"]) / 55) ** 2 - ((dry - c["dry"]) / 90) ** 2)
            basin *= np.exp(-((v_pk - c["pk"]) / 14) ** 2)
            q += c["amp"] * basin
        ripple = 0.55 * np.sin(5.5 * nacl) * np.cos(3.5 * ratio) + 0.25 * np.sin(t_hom / 35.0)
        broad_penalty = 0.002 * np.maximum(v_water + v_lb + v_pk - 1200, 0)
        q = q + ripple - broad_penalty + 0.2 * eb

    return np.asarray(q, dtype=float)


def scenario_oracle(
    project: DOEProject,
    df: pd.DataFrame,
    scenario: str,
    noise_sd: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate synthetic assay outcomes and utility for a misspecification scenario."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    q = latent_quality(out, scenario)
    q_noisy = q + rng.normal(0.0, noise_sd, size=len(out))

    # Convert latent quality into assay-like columns. Different scenarios still use
    # the same assay mapping, so the mismatch is in the response surface.
    dry = _to_num(out, "t_dry_s")
    hom = _to_num(out, "t_hom_s")
    elute = _to_num(out, "V_elute_uL")
    over_dry = np.maximum((dry - 340) / 230, 0) ** 2
    low_elute = np.maximum((42 - elute) / 30, 0) ** 2

    out["yield_ng"] = np.exp(4.55 + 0.34 * q_noisy).clip(0, 60000)
    out["delta_ct"] = np.maximum(0, 4.5 - 0.24 * q_noisy + 0.8 * over_dry + 0.5 * low_elute)
    out["purity_260_230"] = np.clip(1.0 + 0.12 * q_noisy - 0.05 * over_dry, 0.1, 2.4)
    out["purity_260_280"] = np.clip(1.45 + 0.045 * q_noisy, 0.7, 2.3)
    out["fragment_integrity"] = np.clip(4.5 + 0.55 * q_noisy - 0.003 * np.maximum(hom - 240, 0), 0, 10)
    out["failed"] = (q_noisy < 1.5).astype(float)
    out["impurity_score"] = np.maximum(0, 5.5 - 0.42 * q_noisy + 0.5 * over_dry)
    out["latent_quality_true"] = q
    out["scenario"] = scenario
    out["utility"] = ProjectUtilityScorer(project).score(out)
    return out


def _best_true_utility(project: DOEProject, df: pd.DataFrame, scenario: str) -> float:
    return float(scenario_oracle(project, df, scenario, noise_sd=0.0)["utility"].max())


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
            # denser than a trivial low/center/high scan, but still OFAT
            for val in np.linspace(float(p.low), float(p.high), 9):
                r = dict(base); r[p.name] = val; rows.append(r)
    gen = GenericCandidateGenerator(project)
    ofat = pd.DataFrame(rows)
    ofat = gen.apply_constraints(ofat)
    ofat = gen.add_cost_time(ofat)
    reps = int(np.ceil(n / max(1, len(ofat))))
    return pd.concat([ofat] * reps, ignore_index=True).iloc[:n].reset_index(drop=True)


def run_misspecification_benchmark(
    scenarios: Iterable[str] = SCENARIOS,
    seeds: Iterable[int] = (11, 22, 33),
    generations: int = 3,
    batch_size: int = 32,
    pool_size: int = 1024,
    truth_pool_size: int = 8192,
    noise_sd: float = 0.05,
    backend: str = "sklearn",
) -> MisspecificationBenchmarkResult:
    """Compare BO, Sobol/random, and OFAT under multiple synthetic misspecification scenarios.

    Parameters are set for quick validation. Increase batch_size to 96 and
    pool_size/truth_pool_size for a more exhaustive offline benchmark.
    """
    summary_rows = []
    trace_rows = []
    sampled_rows = []
    true_pool_rows = []

    for scenario in scenarios:
        for seed in seeds:
            project = default_spri_project()
            project.random_state = int(seed)
            project.batch_size = int(batch_size)
            project.candidate_pool_size = int(pool_size)
            project.n_exploratory = max(2, min(4, batch_size // 16))
            gen = GenericCandidateGenerator(project)

            truth_pool = scenario_oracle(project, gen.sample(truth_pool_size, method="sobol"), scenario, noise_sd=0.0, seed=seed)
            true_best = float(truth_pool["utility"].max())
            true_pool_rows.append(truth_pool.assign(seed=seed).head(min(2000, len(truth_pool))))

            # BO: D/I first batch then GP BO updates.
            pool0 = gen.sample(pool_size, method="sobol")
            first = GenericCostAwareDOptimalDesign(project, n_select=batch_size, random_state=seed, max_candidates_per_iteration=pool_size).fit_select(pool0)
            obs = scenario_oracle(project, first, scenario, noise_sd=noise_sd, seed=seed)
            observed = obs.copy()
            bo_trace = [float(scenario_oracle(project, observed, scenario, noise_sd=0.0)["utility"].max())]

            for g in range(1, generations):
                pool = gen.sample(pool_size, method="sobol")
                surrogate = GenericBotorchGPSurrogate(project, backend=backend, random_state=seed + g)
                sampler = GenericCostAwareGPSampler(
                    project,
                    batch_size=batch_size,
                    n_exploratory=project.n_exploratory,
                    random_state=seed + g,
                    surrogate=surrogate,
                )
                nxt = sampler.fit_select(observed, pool, utility_col="utility")
                nxt_obs = scenario_oracle(project, nxt, scenario, noise_sd=noise_sd, seed=seed + g)
                observed = pd.concat([observed, nxt_obs], ignore_index=True)
                bo_trace.append(float(scenario_oracle(project, observed, scenario, noise_sd=0.0)["utility"].max()))

            sampled_rows.append(observed.assign(seed=seed, method="BO"))

            # Sobol baseline: same budget, fixed non-adaptive sequence.
            total_n = generations * batch_size
            sobol_candidates = gen.sample(max(pool_size, total_n), method="sobol").iloc[:total_n].reset_index(drop=True)
            sobol_trace = []
            for g in range(generations):
                sobol_trace.append(_best_true_utility(project, sobol_candidates.iloc[: batch_size * (g + 1)], scenario))
            sampled_rows.append(scenario_oracle(project, sobol_candidates, scenario, noise_sd=noise_sd, seed=seed).assign(seed=seed, method="Sobol"))

            # OFAT baseline: one parameter at a time around expected-optimal defaults.
            ofat_candidates = _ofat_design(project, total_n)
            ofat_trace = []
            for g in range(generations):
                ofat_trace.append(_best_true_utility(project, ofat_candidates.iloc[: batch_size * (g + 1)], scenario))
            sampled_rows.append(scenario_oracle(project, ofat_candidates, scenario, noise_sd=noise_sd, seed=seed).assign(seed=seed, method="OFAT"))

            # Use the best value found in the truth pool *or* any tested design
            # as the attainable optimum reference for this finite benchmark.
            # This prevents negative regrets when a structured baseline samples a
            # point absent from the finite truth pool.
            benchmark_best = max(true_best, max(bo_trace), max(sobol_trace), max(ofat_trace))

            traces = {"BO": bo_trace, "Sobol": sobol_trace, "OFAT": ofat_trace}
            for method, tr in traces.items():
                for g, best in enumerate(tr):
                    trace_rows.append({
                        "scenario": scenario,
                        "seed": seed,
                        "generation": g,
                        "method": method,
                        "best_utility": best,
                        "regret": benchmark_best - best,
                        "true_best_utility": benchmark_best,
                    })
                summary_rows.append({
                    "scenario": scenario,
                    "seed": seed,
                    "method": method,
                    "final_best_utility": tr[-1],
                    "final_regret": benchmark_best - tr[-1],
                    "normalized_final_regret": (benchmark_best - tr[-1]) / (abs(benchmark_best) + 1e-8),
                    "true_best_utility": benchmark_best,
                })

    return MisspecificationBenchmarkResult(
        summary=pd.DataFrame(summary_rows),
        traces=pd.DataFrame(trace_rows),
        sampled=pd.concat(sampled_rows, ignore_index=True),
        true_pool=pd.concat(true_pool_rows, ignore_index=True),
    )


def summarize_misspecification(summary: pd.DataFrame) -> pd.DataFrame:
    """Aggregate benchmark summary by scenario and method."""
    agg = (
        summary.groupby(["scenario", "method"], as_index=False)
        .agg(
            mean_final_best_utility=("final_best_utility", "mean"),
            sd_final_best_utility=("final_best_utility", "std"),
            mean_final_regret=("final_regret", "mean"),
            sd_final_regret=("final_regret", "std"),
            mean_normalized_final_regret=("normalized_final_regret", "mean"),
        )
        .sort_values(["scenario", "mean_final_regret"])
    )
    return agg
