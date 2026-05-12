from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


def _project_param_map(project) -> dict[str, Any]:
    return {p.name: p for p in getattr(project, 'parameters', [])}


def _closeness_series(project, df: pd.DataFrame) -> pd.DataFrame:
    """Normalized 0..1 closeness of each parameter to its expected optimum.

    This is a heuristic prior model used for expected outcomes and visualization
    before real assay results are available. It is not the BO surrogate.
    """
    out = {}
    pmap = _project_param_map(project)
    for name, p in pmap.items():
        if name not in df:
            continue
        x = df[name]
        opt = p.expected_optimal if p.expected_optimal is not None else p.fixed_value
        if p.kind == 'categorical':
            if opt is None:
                out[name] = pd.Series(np.ones(len(df)), index=df.index)
            else:
                out[name] = (x.astype(str) == str(opt)).astype(float)
        else:
            xn = pd.to_numeric(x, errors='coerce')
            if opt is None or p.low is None or p.high is None or float(p.high) == float(p.low):
                out[name] = pd.Series(np.ones(len(df)), index=df.index)
            else:
                span = float(p.high) - float(p.low)
                z = (xn - float(opt)) / max(span / 3.0, 1e-8)
                out[name] = np.exp(-(z ** 2))
    return pd.DataFrame(out, index=df.index)


def expected_outcomes_dataframe(project, df: pd.DataFrame) -> pd.DataFrame:
    """Heuristic expected outcomes and expected utility.

    Adds prior/expected columns such as `expected_yield_ng` and
    `expected_utility`. These are used only for planning, visualization, and
    sanity checks before or between experimental rounds.
    """
    if len(df) == 0:
        return pd.DataFrame(index=df.index)
    closeness = _closeness_series(project, df)
    if closeness.empty:
        return pd.DataFrame(index=df.index)

    # module-wise quality scores
    module_map = {p.name: p.module for p in getattr(project, 'parameters', [])}
    scores = {}
    for module in sorted(set(module_map.values())):
        cols = [c for c in closeness.columns if module_map.get(c) == module]
        if cols:
            scores[module] = closeness[cols].mean(axis=1)
    overall = closeness.mean(axis=1)
    lysis = scores.get('lysis', overall)
    extraction = scores.get('extraction', overall)
    elution = scores.get('elution', overall)

    out = pd.DataFrame(index=df.index)
    for outcome in getattr(project, 'outcomes', []):
        name = outcome.name
        lname = name.lower()
        if 'yield' in lname or 'conc' in lname:
            val = 1000.0 * np.power(np.clip(0.45*lysis + 0.40*extraction + 0.15*elution, 0, 1), 1.35)
        elif 'delta_ct' in lname or ('ct' in lname and 'delta' in lname):
            val = 8.0 * (1.0 - extraction) + 4.0 * (1.0 - lysis)
        elif '260_230' in lname:
            val = 1.1 + 1.2 * np.clip(extraction, 0, 1)
        elif '260_280' in lname:
            val = 1.4 + 0.6 * np.clip(0.5*lysis + 0.5*extraction, 0, 1)
        elif 'fragment' in lname or 'integrity' in lname:
            val = 10.0 * np.clip(0.6*lysis + 0.4*elution, 0, 1)
        elif 'failed' in lname:
            risk = 1.0 / (1.0 + np.exp(10.0 * (overall - 0.5)))
            val = risk
        elif 'impurity' in lname or 'contam' in lname:
            val = 10.0 * (1.0 - np.clip(0.6*extraction + 0.4*lysis, 0, 1))
        else:
            # generic: maximize follows quality score, minimize follows inverse
            if getattr(outcome, 'direction', 'maximize') == 'minimize':
                val = 1.0 - overall
            else:
                val = overall
        out[f'expected_{name}'] = np.asarray(val, dtype=float)

    scorer = ProjectUtilityScorer(project)
    tmp = df.copy()
    # expected utility uses expected outcome columns, but should also retain cost/time columns.
    for outcome in getattr(project, 'outcomes', []):
        ename = f'expected_{outcome.name}'
        if ename in out:
            tmp[outcome.name] = out[ename]
    tmp['expected_utility'] = scorer.score(tmp)
    out['expected_utility'] = tmp['expected_utility']
    return out



@dataclass
class UtilityScorer:
    """Legacy scalar utility scorer for fixed SPRI columns."""

    weights: dict[str, float] = field(default_factory=lambda: {
        "yield": 1.0,
        "delta_ct": 1.0,
        "cost": 0.25,
        "time": 0.05,
        "failure": 5.0,
        "impurity": 2.0,
    })
    yield_col: str = "yield_ng"
    delta_ct_col: str = "delta_ct"
    cost_col: str = "estimated_total_cost"
    time_col: str = "estimated_time_min"
    failure_col: str = "failed"
    impurity_col: str = "impurity_score"

    def score(self, df: pd.DataFrame) -> pd.Series:
        y = df[self.yield_col].fillna(0).clip(lower=0) if self.yield_col in df else 0.0
        dct = df[self.delta_ct_col].fillna(0).clip(lower=0) if self.delta_ct_col in df else 0.0
        cost = df[self.cost_col].fillna(0).clip(lower=0) if self.cost_col in df else 0.0
        time = df[self.time_col].fillna(0).clip(lower=0) if self.time_col in df else 0.0
        failure = df[self.failure_col].fillna(0).astype(float) if self.failure_col in df else 0.0
        impurity = df[self.impurity_col].fillna(0).clip(lower=0) if self.impurity_col in df else 0.0
        w = self.weights
        return (w["yield"] * np.log1p(y) - w["delta_ct"] * dct - w["cost"] * cost - w["time"] * time - w["failure"] * failure - w["impurity"] * impurity)


def pareto_mask(values: np.ndarray, maximize: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask for Pareto-efficient rows."""
    V = np.asarray(values, dtype=float)
    if maximize is None:
        maximize = np.ones(V.shape[1], dtype=bool)
    W = V.copy()
    W[:, ~maximize] *= -1
    efficient = np.ones(W.shape[0], dtype=bool)
    for i in range(W.shape[0]):
        if not efficient[i]:
            continue
        dominated = np.all(W >= W[i], axis=1) & np.any(W > W[i], axis=1)
        if dominated.any():
            efficient[i] = False
    return efficient


def summarize_pareto(
    df: pd.DataFrame,
    yield_col: str = "yield_ng",
    cost_col: str = "estimated_total_cost",
    time_col: str = "estimated_time_min",
    delta_ct_col: str = "delta_ct",
    failure_col: str = "failed",
) -> pd.DataFrame:
    """Simple multi-objective Pareto set."""
    cols = [yield_col, cost_col, time_col, delta_ct_col, failure_col]
    clean = df.dropna(subset=[c for c in cols if c in df]).copy()
    V = np.column_stack(
        [
            clean[yield_col].to_numpy(float),
            clean[cost_col].to_numpy(float),
            clean[time_col].to_numpy(float),
            clean[delta_ct_col].to_numpy(float),
            clean[failure_col].astype(float).to_numpy(float),
        ]
    )
    mask = pareto_mask(V, maximize=np.array([True, False, False, False, False]))
    return clean.loc[mask].copy()


@dataclass
class ProjectUtilityScorer:
    """Utility scorer driven by a DOEProject.utility_terms list.

    Missing assay results are treated as absent terms, which allows partially
    observed rows. For example, rows with Nanodrop concentration but missing
    qPCR can still receive a utility score from the available terms.
    """

    project: object
    missing_policy: str = "ignore"  # currently: ignore

    def score(self, df: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.zeros(len(df), dtype=float), index=df.index)
        for term in getattr(self.project, "utility_terms", []):
            if term.outcome not in df:
                continue
            x = pd.to_numeric(df[term.outcome], errors="coerce")
            mask = x.notna()
            if not mask.any():
                continue
            if term.transform == "log1p":
                val = np.log1p(x.clip(lower=0))
            elif term.transform == "negative":
                val = -x
            elif term.transform == "penalty_low":
                threshold = 0.0 if term.threshold is None else float(term.threshold)
                val = -(threshold - x).clip(lower=0)
            else:
                val = x
            out.loc[mask] = out.loc[mask] + float(term.weight) * val.loc[mask]
        return out
