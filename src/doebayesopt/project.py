from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc
import xarray as xr


ParamType = Literal["continuous", "integer", "categorical", "quantized_continuous"]
BoundaryMode = Literal["flexible", "fixed"]


@dataclass
class ParameterSpec:
    name: str
    kind: ParamType
    low: float | None = None
    high: float | None = None
    values: list[Any] | None = None
    mode: BoundaryMode = "flexible"
    fixed_value: Any | None = None
    expected_optimal: Any | None = None
    cost_per_unit: float = 0.0
    time_per_unit: float = 0.0
    quantization: float | None = None
    hard_to_change: bool = False
    setup_cost: float = 0.0
    setup_time: float = 0.0
    max_unique_per_batch: int | None = None
    unit: str = ""
    module: str = "protocol"
    description: str = ""

    def validate(self) -> None:
        if self.kind in {"continuous", "integer", "quantized_continuous"}:
            if self.low is None or self.high is None:
                raise ValueError(f"{self.name}: numeric parameters need low/high bounds.")
            if self.high < self.low:
                raise ValueError(f"{self.name}: high must be >= low.")
        if self.kind == "quantized_continuous" and not self.values and self.quantization is None:
            raise ValueError(f"{self.name}: quantized_continuous parameters need quantization or allowed values.")
        if self.kind == "categorical" and not self.values:
            raise ValueError(f"{self.name}: categorical parameters need values.")
        if self.max_unique_per_batch is not None and self.max_unique_per_batch < 1:
            raise ValueError(f"{self.name}: max_unique_per_batch must be >= 1 when provided.")
        if self.mode == "fixed" and self.fixed_value is None:
            self.fixed_value = self.expected_optimal

    @property
    def is_flexible(self) -> bool:
        return self.mode == "flexible"

    @property
    def is_numeric(self) -> bool:
        return self.kind in {"continuous", "integer", "quantized_continuous"}

    def allowed_numeric_values(self) -> np.ndarray | None:
        """Return explicit/snap levels for quantized numeric parameters."""
        if self.kind != "quantized_continuous":
            return None
        if self.values:
            vals = []
            for v in self.values:
                try:
                    vals.append(float(v))
                except Exception:
                    pass
            if vals:
                arr = np.array(vals, dtype=float)
                return arr[(arr >= float(self.low)) & (arr <= float(self.high))]
        if self.quantization is not None and float(self.quantization) > 0:
            q = float(self.quantization)
            n = int(np.floor((float(self.high) - float(self.low)) / q))
            arr = float(self.low) + q * np.arange(n + 1)
            if arr[-1] < float(self.high) - 1e-9:
                arr = np.r_[arr, float(self.high)]
            return np.unique(np.round(arr, 12))
        return None

    def quantize_array(self, x: np.ndarray) -> np.ndarray:
        """Snap values to allowed quantized levels while preserving numeric ordering."""
        arr = np.asarray(x, dtype=float)
        if self.kind != "quantized_continuous":
            return arr
        levels = self.allowed_numeric_values()
        if levels is not None and len(levels):
            idx = np.abs(arr[:, None] - levels[None, :]).argmin(axis=1)
            return levels[idx]
        return arr


@dataclass
class OutcomeSpec:
    name: str
    direction: Literal["maximize", "minimize", "constraint", "info"] = "maximize"
    default_weight: float = 1.0
    required: bool = False
    unit: str = ""
    description: str = ""


@dataclass
class UtilityTerm:
    outcome: str
    weight: float
    transform: Literal["identity", "log1p", "negative", "penalty_low"] = "identity"
    threshold: float | None = None


@dataclass
class DOEProject:
    name: str = "DIY SPRI DNA extraction optimization"
    description: str = "Cost-aware sequential DOE for lysis and bead cleanup optimization."
    batch_size: int = 96
    n_generations: int = 3
    candidate_pool_size: int = 100_000
    n_exploratory: int = 3
    parameters: list[ParameterSpec] = field(default_factory=list)
    outcomes: list[OutcomeSpec] = field(default_factory=list)
    utility_terms: list[UtilityTerm] = field(default_factory=list)
    interaction_terms: list[tuple[str, str]] = field(default_factory=list)
    base_cost: float = 0.05
    base_time_min: float = 2.0
    random_state: int = 123
    constraints: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        for p in self.parameters:
            p.validate()
        if len({p.name for p in self.parameters}) != len(self.parameters):
            raise ValueError("Parameter names must be unique.")
        if len({o.name for o in self.outcomes}) != len(self.outcomes):
            raise ValueError("Outcome names must be unique.")
        pnames = set(self.parameter_names)
        cleaned = []
        seen = set()
        for a, b in self.interaction_terms:
            if a == b or a not in pnames or b not in pnames:
                continue
            pair = tuple(sorted((a, b)))
            if pair in seen:
                continue
            seen.add(pair)
            cleaned.append(pair)
        self.interaction_terms = cleaned

    @property
    def parameter_names(self) -> list[str]:
        return [p.name for p in self.parameters]

    @property
    def outcome_names(self) -> list[str]:
        return [o.name for o in self.outcomes]

    @property
    def numeric_parameter_names(self) -> list[str]:
        return [p.name for p in self.parameters if p.kind in {"continuous", "integer", "quantized_continuous"}]

    @property
    def hard_to_change_parameters(self) -> list[ParameterSpec]:
        return [p for p in self.parameters if p.hard_to_change]

    @property
    def categorical_parameter_names(self) -> list[str]:
        return [p.name for p in self.parameters if p.kind == "categorical"]

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> "DOEProject":
        data = dict(data)
        data["parameters"] = [ParameterSpec(**p) for p in data.get("parameters", [])]
        data["outcomes"] = [OutcomeSpec(**o) for o in data.get("outcomes", [])]
        data["utility_terms"] = [UtilityTerm(**u) for u in data.get("utility_terms", [])]
        data["interaction_terms"] = [tuple(x) for x in data.get("interaction_terms", [])]
        project = cls(**data)
        project.validate()
        return project

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.write_text(json.dumps(self.to_json_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "DOEProject":
        return cls.from_json_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def default_spri_project() -> DOEProject:
    parameters = [
        ParameterSpec("n_beads", "integer", 0, 10, expected_optimal=5, cost_per_unit=0.00, time_per_unit=0.00, unit="beads", module="lysis"),
        ParameterSpec("t_hom_s", "quantized_continuous", 30, 300, expected_optimal=150, cost_per_unit=0.0, time_per_unit=1 / 60, quantization=30, hard_to_change=True, setup_time=2.0, max_unique_per_batch=6, unit="s", module="lysis"),
        ParameterSpec("V_PK_uL", "continuous", 0, 50, expected_optimal=25, cost_per_unit=0.005, time_per_unit=0.0, unit="µL", module="lysis"),
        ParameterSpec("V_water_uL", "continuous", 0, 1500, expected_optimal=300, cost_per_unit=0.0, time_per_unit=0.0, unit="µL", module="lysis"),
        ParameterSpec("V_LB_uL", "continuous", 0, 1500, expected_optimal=700, cost_per_unit=0.0002, time_per_unit=0.0, unit="µL", module="lysis"),
        ParameterSpec("c_NaCl_M", "continuous", 0, 2.5, expected_optimal=0.5, cost_per_unit=0.02, time_per_unit=0.0, unit="M", module="extraction"),
        ParameterSpec("r_bead", "continuous", 0.4, 2.2, expected_optimal=1.2, cost_per_unit=0.04, time_per_unit=0.0, unit="×", module="extraction"),
        ParameterSpec("n_wash", "integer", 0, 3, expected_optimal=2, cost_per_unit=0.01, time_per_unit=1.0, unit="washes", module="extraction"),
        ParameterSpec("t_dry_s", "quantized_continuous", 0, 600, expected_optimal=180, cost_per_unit=0.0, time_per_unit=1 / 60, quantization=30, hard_to_change=True, setup_time=1.0, max_unique_per_batch=6, unit="s", module="extraction"),
        ParameterSpec("elution_buffer", "categorical", values=["Water", "EB"], expected_optimal="EB", cost_per_unit=0.0, time_per_unit=0.0, unit="", module="elution"),
        ParameterSpec("V_elute_uL", "continuous", 20, 100, expected_optimal=50, cost_per_unit=0.0, time_per_unit=0.0, unit="µL", module="elution"),
    ]
    outcomes = [
        OutcomeSpec("yield_ng", "maximize", 1.0, False, "ng", "Qubit DNA yield"),
        OutcomeSpec("delta_ct", "minimize", 1.0, False, "Ct", "qPCR inhibition / ΔCt"),
        OutcomeSpec("purity_260_230", "maximize", 0.5, False, "ratio", "Nanodrop A260/230"),
        OutcomeSpec("purity_260_280", "maximize", 0.25, False, "ratio", "Nanodrop A260/280"),
        OutcomeSpec("fragment_integrity", "maximize", 0.5, False, "score", "Fragment integrity score"),
        OutcomeSpec("failed", "minimize", 5.0, False, "0/1", "Extraction failure indicator"),
        OutcomeSpec("impurity_score", "minimize", 2.0, False, "score", "Impurity / contamination score"),
    ]
    utility_terms = [
        UtilityTerm("yield_ng", 1.0, "log1p"),
        UtilityTerm("delta_ct", -1.0, "identity"),
        UtilityTerm("estimated_total_cost", -0.25, "identity"),
        UtilityTerm("estimated_time_min", -0.05, "identity"),
        UtilityTerm("failed", -5.0, "identity"),
        UtilityTerm("impurity_score", -2.0, "identity"),
    ]
    interactions = [
        ("n_beads", "t_hom_s"),
        ("V_PK_uL", "t_hom_s"),
        ("V_LB_uL", "V_water_uL"),
        ("c_NaCl_M", "r_bead"),
        ("n_wash", "t_dry_s"),
        ("t_dry_s", "V_elute_uL"),
    ]
    return DOEProject(
        name="DIY SPRI DNA extraction optimization",
        description="Default project for cost-aware sequential optimization of a lysis + DIY SPRI bead cleanup protocol.",
        batch_size=96,
        n_generations=3,
        candidate_pool_size=100_000,
        n_exploratory=3,
        parameters=parameters,
        outcomes=outcomes,
        utility_terms=utility_terms,
        interaction_terms=interactions,
        base_cost=0.05,
        base_time_min=2.0,
        random_state=123,
        constraints={
            "tube_capacity_uL": 1500.0,
            "tissue_equiv_uL": 100.0,
            "steel_bead_displacement_uL": 12.0,
            "apply_spri_volume_constraint": True,
        },
    )


class GenericCandidateGenerator:
    """Candidate generator from an arbitrary DOEProject parameter list."""

    def __init__(self, project: DOEProject):
        self.project = project
        self.project.validate()
        self.rng = np.random.default_rng(project.random_state)

    def sample(self, n: int | None = None, method: Literal["sobol", "lhs", "random"] = "sobol") -> pd.DataFrame:
        project = self.project
        n = int(n or project.candidate_pool_size)
        flex = [p for p in project.parameters if p.is_flexible]
        d = max(1, len(flex))
        if method == "sobol":
            sampler = qmc.Sobol(d=d, scramble=True, seed=int(self.rng.integers(1, 1_000_000)))
            m = int(np.ceil(np.log2(max(2, n))))
            U = sampler.random_base2(m=m)[:n]
        elif method == "lhs":
            sampler = qmc.LatinHypercube(d=d, seed=int(self.rng.integers(1, 1_000_000)))
            U = sampler.random(n)
        elif method == "random":
            U = self.rng.random((n, d))
        else:
            raise ValueError(f"Unknown method: {method}")

        data: dict[str, Any] = {}
        j = 0
        for p in project.parameters:
            if p.mode == "fixed":
                val = p.fixed_value if p.fixed_value is not None else p.expected_optimal
                data[p.name] = np.repeat(val, n)
                continue
            u = U[:, j]
            j += 1
            if p.kind in {"continuous", "quantized_continuous"}:
                vals = float(p.low) + u * (float(p.high) - float(p.low))
                if p.kind == "quantized_continuous":
                    vals = p.quantize_array(vals)
                data[p.name] = vals
            elif p.kind == "integer":
                vals = np.floor(float(p.low) + u * (float(p.high) - float(p.low) + 1)).astype(int)
                data[p.name] = np.clip(vals, int(p.low), int(p.high))
            elif p.kind == "categorical":
                values = list(p.values or [])
                idx = np.floor(u * len(values)).astype(int)
                idx = np.clip(idx, 0, len(values) - 1)
                data[p.name] = np.array(values, dtype=object)[idx]
        df = pd.DataFrame(data)
        df["protocol_class"] = "candidate"
        df = self.snap_quantized(df)
        df = self.apply_constraints(df)
        df = self.add_cost_time(df)
        return df.reset_index(drop=True)

    def snap_quantized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Snap quantized continuous variables in an existing design/results table."""
        out = df.copy()
        for p in self.project.parameters:
            if p.kind == "quantized_continuous" and p.name in out:
                vals = pd.to_numeric(out[p.name], errors="coerce").to_numpy(float)
                good = np.isfinite(vals)
                snapped = vals.copy()
                if good.any():
                    snapped[good] = p.quantize_array(vals[good])
                out[p.name] = snapped
        return out

    def apply_constraints(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.project.constraints
        out = df.copy()
        if c.get("apply_spri_volume_constraint", False):
            tissue = float(c.get("tissue_equiv_uL", 0.0))
            disp = float(c.get("steel_bead_displacement_uL", 0.0)) * out.get("n_beads", 0)
            total = tissue + disp
            for col in ["V_PK_uL", "V_water_uL", "V_LB_uL"]:
                if col in out:
                    total = total + pd.to_numeric(out[col], errors="coerce").fillna(0)
            out["total_tube_volume_uL"] = total
            out = out[out["total_tube_volume_uL"] <= float(c.get("tube_capacity_uL", 1500.0))]
            if {"V_PK_uL", "V_water_uL", "V_LB_uL"}.issubset(out.columns):
                out["total_lysis_uL"] = out["V_PK_uL"] + out["V_water_uL"] + out["V_LB_uL"]
        return out

    def add_cost_time(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        cost = np.full(len(out), self.project.base_cost, dtype=float)
        time = np.full(len(out), self.project.base_time_min, dtype=float)
        for p in self.project.parameters:
            if p.name not in out:
                continue
            vals = out[p.name]
            exp = p.expected_optimal if p.expected_optimal is not None else p.fixed_value
            if exp is None:
                delta = np.zeros(len(out), dtype=float)
            elif p.kind == "categorical":
                delta = (vals.astype(str) != str(exp)).astype(float).to_numpy()
            else:
                delta = np.abs(pd.to_numeric(vals, errors="coerce").fillna(float(exp)) - float(exp)).to_numpy()
            cost += p.cost_per_unit * delta
            time += p.time_per_unit * delta
        out["estimated_reagent_cost"] = cost
        out["estimated_time_min"] = time
        out["estimated_total_cost"] = cost
        return out

    def add_batch_cost_time(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add hard-to-change setup cost/time based on unique levels in a batch.

        Setup burden is reported as batch-level columns and also distributed as
        `batch_adjusted_total_cost` / `batch_adjusted_time_min` for utility or
        acquisition penalties.
        """
        out = self.add_cost_time(self.snap_quantized(df)).copy()
        setup_cost = 0.0
        setup_time = 0.0
        desc = []
        for p in self.project.hard_to_change_parameters:
            if p.name not in out:
                continue
            n_unique = int(out[p.name].dropna().nunique())
            setup_cost += float(p.setup_cost) * n_unique
            setup_time += float(p.setup_time) * n_unique
            desc.append(f"{p.name}:{n_unique}")
            out[f"n_unique_{p.name}"] = n_unique
        n = max(len(out), 1)
        out["estimated_batch_setup_cost"] = setup_cost
        out["estimated_batch_setup_time_min"] = setup_time
        out["hard_to_change_summary"] = ";".join(desc)
        out["batch_adjusted_total_cost"] = out["estimated_total_cost"] + setup_cost / n
        out["batch_adjusted_time_min"] = out["estimated_time_min"] + setup_time / n
        return out


def encode_design_for_xarray(project: DOEProject, df: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    mat = np.full((len(df), len(project.parameters)), np.nan, dtype=float)
    category_maps: dict[str, dict[str, int]] = {}
    for j, p in enumerate(project.parameters):
        if p.name not in df:
            continue
        if p.kind == "categorical":
            values = list(p.values or sorted(df[p.name].dropna().astype(str).unique()))
            mapper = {str(v): k for k, v in enumerate(values)}
            category_maps[p.name] = mapper
            mat[:, j] = df[p.name].astype(str).map(mapper).astype(float)
        else:
            mat[:, j] = pd.to_numeric(df[p.name], errors="coerce").to_numpy(dtype=float)
    return mat, {"category_maps": category_maps}


def project_to_dataset(project: DOEProject, designs: dict[int, pd.DataFrame] | list[pd.DataFrame], results: pd.DataFrame | None = None) -> xr.Dataset:
    if isinstance(designs, list):
        design_map = {i: d for i, d in enumerate(designs)}
    else:
        design_map = dict(designs)
    generations = sorted(design_map)
    max_n = max((len(design_map[g]) for g in generations), default=0)
    P = len(project.parameters)
    O = len(project.outcomes)
    design_arr = np.full((len(generations), max_n, P), np.nan, dtype=float)
    cost_arr = np.full((len(generations), max_n), np.nan, dtype=float)
    time_arr = np.full((len(generations), max_n), np.nan, dtype=float)
    batch_cost_arr = np.full((len(generations), max_n), np.nan, dtype=float)
    batch_time_arr = np.full((len(generations), max_n), np.nan, dtype=float)
    setup_cost_arr = np.full((len(generations), max_n), np.nan, dtype=float)
    setup_time_arr = np.full((len(generations), max_n), np.nan, dtype=float)
    utility_arr = np.full((len(generations), max_n), np.nan, dtype=float)
    well_arr = np.full((len(generations), max_n), "", dtype="U16")
    role_arr = np.full((len(generations), max_n), "", dtype="U64")
    attrs_extra: dict[str, Any] = {"category_maps": {}}

    for gi, g in enumerate(generations):
        df = design_map[g].reset_index(drop=True)
        enc, meta = encode_design_for_xarray(project, df)
        n = len(df)
        design_arr[gi, :n, :] = enc
        attrs_extra["category_maps"].update(meta["category_maps"])
        for col, arr in [
            ("estimated_total_cost", cost_arr),
            ("estimated_time_min", time_arr),
            ("batch_adjusted_total_cost", batch_cost_arr),
            ("batch_adjusted_time_min", batch_time_arr),
            ("estimated_batch_setup_cost", setup_cost_arr),
            ("estimated_batch_setup_time_min", setup_time_arr),
            ("utility", utility_arr),
        ]:
            if col in df:
                arr[gi, :n] = pd.to_numeric(df[col], errors="coerce").to_numpy()
        if "well" in df:
            well_arr[gi, :n] = df["well"].fillna("").astype(str).to_numpy(dtype="U16")
        if "batch_role" in df:
            role_arr[gi, :n] = df["batch_role"].fillna("").astype(str).to_numpy(dtype="U64")

    outcome_arr = np.full((len(generations), max_n, O), np.nan, dtype=float)
    if results is not None and len(results):
        res = results.copy()
        if "generation" not in res:
            if "batch_id" in res:
                res["generation"] = res["batch_id"]
            else:
                res["generation"] = 0
        if "sample" not in res:
            res["sample"] = res.groupby("generation").cumcount()
        gen_index = {g: i for i, g in enumerate(generations)}
        for _, row in res.iterrows():
            g = int(row["generation"])
            s = int(row["sample"])
            if g not in gen_index or s >= max_n:
                continue
            gi = gen_index[g]
            for oi, name in enumerate(project.outcome_names):
                if name in row:
                    outcome_arr[gi, s, oi] = pd.to_numeric(pd.Series([row[name]]), errors="coerce").iloc[0]

    ds = xr.Dataset(
        data_vars={
            "design_value": (("generation", "sample", "parameter"), design_arr),
            "outcome_value": (("generation", "sample", "outcome"), outcome_arr),
            "estimated_total_cost": (("generation", "sample"), cost_arr),
            "estimated_time_min": (("generation", "sample"), time_arr),
            "batch_adjusted_total_cost": (("generation", "sample"), batch_cost_arr),
            "batch_adjusted_time_min": (("generation", "sample"), batch_time_arr),
            "estimated_batch_setup_cost": (("generation", "sample"), setup_cost_arr),
            "estimated_batch_setup_time_min": (("generation", "sample"), setup_time_arr),
            "utility": (("generation", "sample"), utility_arr),
            "well": (("generation", "sample"), well_arr),
            "batch_role": (("generation", "sample"), role_arr),
        },
        coords={
            "generation": generations,
            "sample": np.arange(max_n),
            "parameter": project.parameter_names,
            "outcome": project.outcome_names,
        },
        attrs={
            "project_json": json.dumps(project.to_json_dict()),
            "category_maps_json": json.dumps(attrs_extra["category_maps"]),
        },
    )
    return ds


def save_project_dataset(ds: xr.Dataset, path: str | Path) -> None:
    ds.to_netcdf(path)


def load_project_dataset(path: str | Path) -> tuple[DOEProject, xr.Dataset]:
    ds = xr.load_dataset(path)
    project = DOEProject.from_json_dict(json.loads(ds.attrs["project_json"]))
    return project, ds
