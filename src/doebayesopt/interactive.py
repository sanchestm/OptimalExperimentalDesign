"""ipywidgets notebook interface for SPRI/DOE project design."""
from __future__ import annotations

from io import BytesIO
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from .generic import GenericCostAwareDOptimalDesign, GenericCostAwareGPSampler
from .project import (
    DOEProject,
    GenericCandidateGenerator,
    OutcomeSpec,
    ParameterSpec,
    UtilityTerm,
    default_spri_project,
    project_to_dataset,
    save_project_dataset,
)
from .utility import ProjectUtilityScorer, expected_outcomes_dataframe
from .plots import pairwise_utility_figure
from .ml_models import ModelDiagnostics

PARAMETER_COLUMNS = [
    "name", "module", "kind", "mode", "low", "high", "values", "fixed_value",
    "expected_optimal", "cost_per_unit", "time_per_unit", "quantization",
    "hard_to_change", "setup_cost", "setup_time", "max_unique_per_batch",
    "unit", "description",
]
OUTCOME_COLUMNS = ["name", "direction", "default_weight", "required", "unit", "description"]
UTILITY_COLUMNS = ["outcome", "weight", "transform", "threshold"]

COLUMN_WIDTHS = {
    "name": "170px", "module": "110px", "kind": "115px", "mode": "115px", "low": "90px",
    "high": "90px", "values": "190px", "fixed_value": "110px", "expected_optimal": "125px",
    "cost_per_unit": "115px", "time_per_unit": "115px", "quantization": "110px",
    "hard_to_change": "125px", "setup_cost": "105px", "setup_time": "105px",
    "max_unique_per_batch": "160px", "unit": "80px", "description": "260px",
    "direction": "115px", "default_weight": "115px", "required": "80px", "outcome": "170px",
    "weight": "90px", "transform": "115px", "threshold": "100px",
}


def project_to_tables(project: DOEProject) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ptab = pd.DataFrame([p.__dict__ for p in project.parameters]).reindex(columns=PARAMETER_COLUMNS)
    ptab["values"] = ptab["values"].apply(lambda x: ",".join(map(str, x)) if isinstance(x, list) else ("" if x is None else str(x)))
    otab = pd.DataFrame([o.__dict__ for o in project.outcomes]).reindex(columns=OUTCOME_COLUMNS)
    utab = pd.DataFrame([u.__dict__ for u in project.utility_terms]).reindex(columns=UTILITY_COLUMNS)
    return ptab, otab, utab


def _is_blank(x) -> bool:
    if x is None:
        return True
    try:
        if pd.isna(x):
            return True
    except Exception:
        pass
    if isinstance(x, str):
        s = x.strip()
        return s == "" or s.lower() in {"nan", "none", "null"}
    return False


def _widget_value_to_string(x) -> str:
    return "" if _is_blank(x) else str(x)


def _to_float(x, default=None, field: str = "value"):
    if _is_blank(x):
        return default
    try:
        return float(str(x).strip())
    except Exception as exc:
        raise ValueError(f"Could not parse numeric field '{field}' from value {x!r}.") from exc


def _to_bool(x) -> bool:
    if isinstance(x, bool):
        return x
    if _is_blank(x):
        return False
    if isinstance(x, (int, float)):
        return bool(x)
    return str(x).strip().lower() in {"1", "true", "t", "yes", "y"}


def _parse_value(x):
    if _is_blank(x):
        return None
    if isinstance(x, str):
        s = x.strip()
        try:
            return float(s)
        except ValueError:
            return s
    return x


class EditableDataFrameTable:
    def __init__(self, df: pd.DataFrame, columns: list[str], title: str = "Table"):
        import ipywidgets as W
        self.W = W
        self.columns = list(columns)
        self.title = title
        self._df = df.reindex(columns=self.columns).copy().fillna("")
        self._row_widgets = []
        self.add_btn = W.Button(description="Add row", icon="plus", button_style="success")
        self.delete_btn = W.Button(description="Delete selected", icon="trash", button_style="danger")
        self.clear_btn = W.Button(description="Clear table", icon="eraser")
        self.add_btn.on_click(lambda _: self.add_row())
        self.delete_btn.on_click(lambda _: self.delete_selected())
        self.clear_btn.on_click(lambda _: self.set_dataframe(pd.DataFrame(columns=self.columns)))
        self.table_box = W.VBox()
        self.scroll_box = W.Box([self.table_box], layout=W.Layout(overflow_x="auto", overflow_y="auto", max_height="420px", border="1px solid #ddd", padding="6px", width="100%"))
        self.widget = W.VBox([W.HBox([W.HTML(f"<b>{self.title}</b>"), self.add_btn, self.delete_btn, self.clear_btn], layout=W.Layout(align_items="center", gap="8px")), self.scroll_box])
        self._rebuild()

    def _cell_width(self, col: str) -> str:
        return COLUMN_WIDTHS.get(col, "110px")

    def _new_cell(self, col: str, value):
        return self.W.Text(value=_widget_value_to_string(value), placeholder=col, layout=self.W.Layout(width=self._cell_width(col), margin="0 2px 0 0"), continuous_update=False)

    def _rebuild(self):
        W = self.W
        header = [W.HTML("<b>drop</b>", layout=W.Layout(width="54px", margin="0 2px 0 0"))]
        header.extend(W.HTML(f"<b>{col}</b>", layout=W.Layout(width=self._cell_width(col), margin="0 2px 0 0")) for col in self.columns)
        rows = [W.HBox(header, layout=W.Layout(width="max-content"))]
        self._row_widgets = []
        for _, row in self._df.iterrows():
            drop = W.Checkbox(value=False, indent=False, layout=W.Layout(width="54px"))
            cells = {col: self._new_cell(col, row.get(col, "")) for col in self.columns}
            rows.append(W.HBox([drop] + [cells[col] for col in self.columns], layout=W.Layout(width="max-content")))
            self._row_widgets.append({"drop": drop, "cells": cells})
        self.table_box.children = tuple(rows)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([{col: row["cells"][col].value for col in self.columns} for row in self._row_widgets], columns=self.columns)

    def set_dataframe(self, df: pd.DataFrame):
        self._df = df.reindex(columns=self.columns).copy().fillna("")
        self._rebuild()

    def add_row(self, values: dict | None = None):
        current = self.to_dataframe()
        new_row = {col: "" for col in self.columns}
        if values:
            new_row.update(values)
        self._df = pd.concat([current, pd.DataFrame([new_row])], ignore_index=True)
        self._rebuild()

    def delete_selected(self):
        df = self.to_dataframe()
        keep = [not bool(row["drop"].value) for row in self._row_widgets]
        self._df = df.loc[keep].reset_index(drop=True)
        self._rebuild()


class InteractionMatrixWidget:
    """Upper-triangular boolean interaction selector."""

    def __init__(self, names: list[str], pairs: list[tuple[str, str]] | None = None):
        import ipywidgets as W
        self.W = W
        self.names = list(names)
        self.selected = {tuple(sorted(p)) for p in (pairs or [])}
        self.add_all_btn = W.Button(description="Add all", icon="plus", button_style="success")
        self.clear_btn = W.Button(description="Remove all", icon="minus")
        self.refresh_btn = W.Button(description="Refresh from parameters", icon="refresh")
        self.add_all_btn.on_click(lambda _: self.set_all(True))
        self.clear_btn.on_click(lambda _: self.set_all(False))
        self.grid_box = W.VBox()
        self.widget = W.VBox([W.HBox([W.HTML("<b>Interaction terms (parameter × parameter)</b>"), self.add_all_btn, self.clear_btn, self.refresh_btn], layout=W.Layout(align_items="center", gap="8px")), W.Box([self.grid_box], layout=W.Layout(overflow_x="auto", border="1px solid #ddd", padding="6px", max_height="320px"))])
        self._boxes = {}
        self._rebuild()

    def update_names(self, names: list[str], pairs: list[tuple[str, str]] | None = None):
        old = self.selected_pairs()
        self.names = list(names)
        self.selected = {tuple(sorted(p)) for p in (pairs if pairs is not None else old)}
        self._rebuild()

    def _rebuild(self):
        W = self.W
        rows = []
        header = [W.HTML("", layout=W.Layout(width="130px"))] + [W.HTML(f"<b>{n}</b>", layout=W.Layout(width="82px")) for n in self.names]
        rows.append(W.HBox(header))
        self._boxes = {}
        for i, a in enumerate(self.names):
            row = [W.HTML(f"<b>{a}</b>", layout=W.Layout(width="130px"))]
            for j, b in enumerate(self.names):
                if j <= i:
                    row.append(W.HTML("—", layout=W.Layout(width="82px")))
                else:
                    pair = tuple(sorted((a, b)))
                    cb = W.Checkbox(value=pair in self.selected, indent=False, layout=W.Layout(width="82px"))
                    self._boxes[pair] = cb
                    row.append(cb)
            rows.append(W.HBox(row))
        self.grid_box.children = tuple(rows)

    def set_all(self, value: bool = True):
        for cb in self._boxes.values():
            cb.value = value

    def selected_pairs(self) -> list[tuple[str, str]]:
        return [pair for pair, cb in self._boxes.items() if cb.value]


def project_from_tables(name: str, description: str, batch_size: int, n_generations: int, candidate_pool_size: int, n_exploratory: int, random_state: int, parameter_table: pd.DataFrame, outcome_table: pd.DataFrame, utility_table: pd.DataFrame, interaction_pairs: list[tuple[str, str]] | None = None, constraints: dict | None = None) -> DOEProject:
    params = []
    parameter_table = parameter_table.copy().fillna("")
    for _, r in parameter_table.iterrows():
        if _is_blank(r.get("name")):
            continue
        kind = str(r.get("kind", "continuous") or "continuous").strip() or "continuous"
        mode = str(r.get("mode", "flexible") or "flexible").strip() or "flexible"
        raw_values = "" if _is_blank(r.get("values")) else str(r.get("values"))
        values = [v.strip() for v in raw_values.split(",") if v.strip()] or None
        if kind == "categorical":
            low = high = None
        else:
            low = _to_float(r.get("low"), default=None, field=f"{r.get('name')}.low")
            high = _to_float(r.get("high"), default=None, field=f"{r.get('name')}.high")
        max_unique = _to_float(r.get("max_unique_per_batch"), default=None, field=f"{r.get('name')}.max_unique_per_batch")
        params.append(ParameterSpec(
            name=str(r["name"]).strip(),
            module=str(r.get("module", "protocol") or "protocol").strip() or "protocol",
            kind=kind,
            mode=mode,
            low=low,
            high=high,
            values=values,
            fixed_value=_parse_value(r.get("fixed_value")),
            expected_optimal=_parse_value(r.get("expected_optimal")),
            cost_per_unit=_to_float(r.get("cost_per_unit"), default=0.0),
            time_per_unit=_to_float(r.get("time_per_unit"), default=0.0),
            quantization=_to_float(r.get("quantization"), default=None, field=f"{r.get('name')}.quantization"),
            hard_to_change=_to_bool(r.get("hard_to_change", False)),
            setup_cost=_to_float(r.get("setup_cost"), default=0.0, field=f"{r.get('name')}.setup_cost"),
            setup_time=_to_float(r.get("setup_time"), default=0.0, field=f"{r.get('name')}.setup_time"),
            max_unique_per_batch=None if max_unique is None else int(max_unique),
            unit="" if _is_blank(r.get("unit")) else str(r.get("unit")),
            description="" if _is_blank(r.get("description")) else str(r.get("description")),
        ))
    outcomes = []
    outcome_table = outcome_table.copy().fillna("")
    for _, r in outcome_table.iterrows():
        if _is_blank(r.get("name")):
            continue
        outcomes.append(OutcomeSpec(name=str(r["name"]).strip(), direction=str(r.get("direction", "maximize") or "maximize").strip() or "maximize", default_weight=_to_float(r.get("default_weight"), default=1.0), required=_to_bool(r.get("required", False)), unit="" if _is_blank(r.get("unit")) else str(r.get("unit")), description="" if _is_blank(r.get("description")) else str(r.get("description"))))
    utility_terms = []
    utility_table = utility_table.copy().fillna("")
    for _, r in utility_table.iterrows():
        if _is_blank(r.get("outcome")):
            continue
        utility_terms.append(UtilityTerm(outcome=str(r["outcome"]).strip(), weight=_to_float(r.get("weight"), default=1.0), transform=str(r.get("transform", "identity") or "identity").strip() or "identity", threshold=_to_float(r.get("threshold"), default=None)))
    project = DOEProject(name=name, description=description, batch_size=int(batch_size), n_generations=int(n_generations), candidate_pool_size=int(candidate_pool_size), n_exploratory=int(n_exploratory), parameters=params, outcomes=outcomes, utility_terms=utility_terms, interaction_terms=list(interaction_pairs or []), random_state=int(random_state), constraints=constraints or default_spri_project().constraints)
    project.validate()
    return project


def _term_py(term: UtilityTerm) -> str:
    if term.transform == 'log1p':
        core = f"np.log1p({term.outcome})"
    elif term.transform == 'negative':
        core = f"-({term.outcome})"
    elif term.transform == 'penalty_low':
        th = 0.0 if term.threshold is None else term.threshold
        core = f"-np.maximum({th} - {term.outcome}, 0.0)"
    else:
        core = term.outcome
    return f"({term.weight}) * ({core})"


def _latex_name(name: str) -> str:
    """Render variable names with underscores safely in LaTeX."""
    return r"\mathrm{" + str(name).replace("_", r"\_") + "}"


def _term_tex(term: UtilityTerm) -> str:
    name = _latex_name(term.outcome)
    if term.transform == 'log1p':
        core = rf"\log\left(1+{name}\right)"
    elif term.transform == 'negative':
        core = rf"- {name}"
    elif term.transform == 'penalty_low':
        th = 0.0 if term.threshold is None else term.threshold
        core = rf"-\max\left({th} - {name}, 0\right)"
    else:
        core = name
    return rf"({term.weight})\,{core}"


def build_formula_blocks(project: DOEProject) -> dict[str, str]:
    params = project.parameter_names
    inters = [f"{a}*{b}" for a, b in project.interaction_terms]
    py_cost = "estimated_total_cost = base_cost + " + " + ".join([f"{p.cost_per_unit}*distance({p.name}, {repr(p.expected_optimal)})" for p in project.parameters if p.cost_per_unit])
    py_time = "estimated_time_min = base_time_min + " + " + ".join([f"{p.time_per_unit}*distance({p.name}, {repr(p.expected_optimal)})" for p in project.parameters if p.time_per_unit])
    if py_cost.endswith(" + "):
        py_cost += "0.0"
    if py_time.endswith(" + "):
        py_time += "0.0"
    py_latent = "\n".join([
        "# staged latent model",
        f"R = beta_R0 + sum(beta_R[p] * p for p in {params!r}) + sum(beta_R_int[i] * term for term in {inters!r})",
        f"I = beta_I0 + sum(beta_I[p] * p for p in {params!r}) + sum(beta_I_int[i] * term for term in {inters!r})",
        f"F = beta_F0 + sum(beta_F[p] * p for p in {params!r}) + sum(beta_F_int[i] * term for term in {inters!r})",
        "# outcomes are linked to latent states and direct extraction/elution effects",
    ])
    out_lines = []
    for o in project.outcomes:
        out_lines.append(f"{o.name} = alpha_{o.name} + lambda_{o.name}_R*R + lambda_{o.name}_I*I + lambda_{o.name}_F*F + direct_effects(x)")
    py_utility = "utility = " + " + ".join([_term_py(t) for t in project.utility_terms])
    py_acq = "acquisition = ExpectedImprovement(mu(x), sigma(x), best_f) / (estimated_total_cost ** alpha_cost)"
    tex_latent = r"\begin{aligned} R(x) &= \beta_{R0} + \sum_j \beta_{Rj} x_j + \sum_{(j,k)\in \mathcal{I}} \beta_{R,jk} x_j x_k \\ I(x) &= \beta_{I0} + \sum_j \beta_{Ij} x_j + \sum_{(j,k)\in \mathcal{I}} \beta_{I,jk} x_j x_k \\ F(x) &= \beta_{F0} + \sum_j \beta_{Fj} x_j + \sum_{(j,k)\in \mathcal{I}} \beta_{F,jk} x_j x_k \end{aligned}"
    tex_out = r"\begin{aligned} y_m(x) &= \alpha_m + \lambda_{mR}R(x) + \lambda_{mI}I(x) + \lambda_{mF}F(x) + \eta_m^\top x_E \end{aligned}"
    tex_utility = r"U(x) = " + " + ".join([_term_tex(t) for t in project.utility_terms])
    tex_acq = r"a(x) = \frac{\mathrm{EI}(x)}{\mathrm{Cost}(x)^{\alpha}}"
    return {
        "python": "\n\n".join([py_cost, py_time, py_latent, "\n".join(out_lines), py_utility, py_acq]),
        "latex": "\n\n".join([tex_latent, tex_out, tex_utility, tex_acq]),
    }


def make_surface_dataframe(project: DOEProject, x_name: str, y_name: str, n: int = 40) -> pd.DataFrame:
    pmap = {p.name: p for p in project.parameters}
    px, py = pmap[x_name], pmap[y_name]
    xv = np.linspace(float(px.low), float(px.high), n) if px.kind != 'categorical' else np.arange(len(px.values or []))
    yv = np.linspace(float(py.low), float(py.high), n) if py.kind != 'categorical' else np.arange(len(py.values or []))
    rows = []
    base = {p.name: (p.fixed_value if p.mode == 'fixed' and p.fixed_value is not None else (p.expected_optimal if p.expected_optimal is not None else (p.values[0] if p.kind == 'categorical' and p.values else p.low))) for p in project.parameters}
    for a in xv:
        for b in yv:
            row = dict(base)
            row[x_name] = px.values[int(a)] if px.kind == 'categorical' else a
            row[y_name] = py.values[int(b)] if py.kind == 'categorical' else b
            rows.append(row)
    df = pd.DataFrame(rows)
    df = GenericCandidateGenerator(project).apply_constraints(df)
    df = GenericCandidateGenerator(project).add_cost_time(df)
    df = pd.concat([df, expected_outcomes_dataframe(project, df)], axis=1)
    return df


class SPRIDOEWidgetsApp:
    def __init__(self, project: DOEProject | None = None):
        self.project = project or default_spri_project()
        self.designs: dict[int, pd.DataFrame] = {}
        self.results = pd.DataFrame()
        self.saved_files: list[Path] = []
        self._build()

    @staticmethod
    def _slug(text: str) -> str:
        raw = str(text or "doebayesopt_project").strip().lower()
        out = []
        for ch in raw:
            if ch.isalnum(): out.append(ch)
            elif ch in {" ", "-", "_", "."}: out.append("_")
        slug = "".join(out).strip("_")
        while "__" in slug:
            slug = slug.replace("__", "_")
        return slug or "doebayesopt_project"

    def _output_dir(self) -> Path:
        path = Path(self.output_dir.value).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _resolve_output_path(self, path_text: str) -> Path:
        path = Path(str(path_text).strip()).expanduser()
        if not path.is_absolute():
            path = self._output_dir() / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _record_saved(self, *paths: Path):
        for path in paths:
            if path is None: continue
            p = Path(path)
            if p not in self.saved_files: self.saved_files.append(p)
        if self.saved_files:
            items = "".join(f"<li><code>{p}</code></li>" for p in self.saved_files[-12:])
            self.saved_files_box.value = f"<b>Saved outputs</b><ul>{items}</ul>"

    def _autosave_project_files(self, project: DOEProject) -> list[Path]:
        outdir = self._output_dir(); slug = self._slug(project.name)
        ptab, otab, utab = self._read_tables()
        paths = []
        project_json = outdir / f"{slug}_project.json"; project_json.write_text(json.dumps(project.to_json_dict(), indent=2)); paths.append(project_json)
        pair_json = outdir / f"{slug}_interaction_terms.json"; pair_json.write_text(json.dumps(self.interaction_table.selected_pairs(), indent=2)); paths.append(pair_json)
        for name, table in [("parameters", ptab), ("outcomes", otab), ("utility_terms", utab)]:
            p = outdir / f"{slug}_{name}.csv"; table.to_csv(p, index=False); paths.append(p)
        return paths

    def _autosave_dataframe(self, df: pd.DataFrame, filename: str) -> Path:
        path = self._output_dir() / filename; df.to_csv(path, index=False); return path

    def _autosave_dataset(self, project: DOEProject) -> Path | None:
        if not self.designs: return None
        ds = project_to_dataset(project, self.designs, self.results if not self.results.empty else None)
        path = self._resolve_output_path(self.save_path.value); save_project_dataset(ds, str(path)); return path

    def _maybe_autosave(self, project: DOEProject, extra_paths: list[Path] | None = None):
        if not self.autosave.value: return
        paths = self._autosave_project_files(project)
        if extra_paths: paths.extend(extra_paths)
        ds_path = self._autosave_dataset(project)
        if ds_path is not None: paths.append(ds_path)
        self._record_saved(*paths)

    def _build(self):
        import ipywidgets as W
        self.W = W
        ptab, otab, utab = project_to_tables(self.project)
        self.name = W.Text(value=self.project.name, description="Project", layout=W.Layout(width="80%"))
        self.description = W.Textarea(value=self.project.description, description="Description", layout=W.Layout(width="80%", height="70px"))
        self.batch_size = W.IntText(value=self.project.batch_size, description="Batch size")
        self.n_generations = W.IntText(value=self.project.n_generations, description="Generations")
        self.pool_size = W.IntText(value=self.project.candidate_pool_size, description="Pool size")
        self.n_exploratory = W.IntText(value=self.project.n_exploratory, description="Exploratory")
        self.random_state = W.IntText(value=self.project.random_state, description="Seed")
        self.output_dir = W.Text(value=f"doebayesopt_outputs/{self._slug(self.project.name)}", description="Output folder", layout=W.Layout(width="80%"))
        self.autosave = W.Checkbox(value=True, description="Auto-save after each action", indent=False, layout=W.Layout(width="260px"))
        self.param_table = EditableDataFrameTable(ptab, PARAMETER_COLUMNS, title="Parameters: boundaries, quantization, hard-to-change setup costs, expected optima, cost, and time")
        self.outcome_table = EditableDataFrameTable(otab, OUTCOME_COLUMNS, title="Outcomes: editable assay/readout definitions")
        self.utility_table = EditableDataFrameTable(utab, UTILITY_COLUMNS, title="Utility terms: editable weights and transforms")
        self.interaction_table = InteractionMatrixWidget(self.project.parameter_names, self.project.interaction_terms)
        self.interaction_table.refresh_btn.on_click(lambda _: self.interaction_table.update_names(self._parameter_names_from_table()))

        self.results_upload = W.FileUpload(accept=".csv", multiple=False, description="Upload results CSV")
        self.results_path = W.Text(value="", description="or CSV path", layout=W.Layout(width="80%"))
        self.save_path = W.Text(value="doebayesopt_project.nc", description="Save .nc", layout=W.Layout(width="60%"))
        self.assay_format_note = W.HTML(value=(
            "<b>Assay results CSV format</b>: either upload a complete table with protocol parameter columns "
            "and assay columns, or upload an assay-only table with <code>generation</code> plus "
            "<code>sample</code> or <code>well</code>. Outcome columns may include "
            "<code>yield_ng</code>, <code>delta_ct</code>, <code>purity_260_230</code>, "
            "<code>purity_260_280</code>, <code>fragment_integrity</code>, <code>failed</code>, "
            "and <code>impurity_score</code>. Missing assay values can be left blank/NaN."
        ))
        self.status = W.HTML(value="")
        self.saved_files_box = W.HTML(value="")

        self.summary_out = W.Output(layout=W.Layout(border="1px solid #ddd", padding="8px"))
        self.formula_out = W.Output(layout=W.Layout(border="1px solid #ddd", padding="8px"))
        self.preview_out = W.Output(layout=W.Layout(border="1px solid #ddd", padding="8px"))
        self.plot_out = W.Output(layout=W.Layout(border="1px solid #ddd", padding="8px"))
        self.diagnostics_out = W.Output(layout=W.Layout(border="1px solid #ddd", padding="8px"))
        self.tabs = W.Tab(children=[self.summary_out, self.formula_out, self.preview_out, self.plot_out, self.diagnostics_out])
        for i, title in enumerate(["Summary", "Formulas", "Tables", "Plots", "Model diagnostics"]):
            self.tabs.set_title(i, title)

        self.btn_validate = W.Button(description="Validate project", button_style="info")
        self.btn_first = W.Button(description="Generate first DOE", button_style="success")
        self.btn_load = W.Button(description="Load assay results", button_style="warning")
        self.btn_next = W.Button(description="Propose next batch", button_style="primary")
        self.btn_save = W.Button(description="Save xarray Dataset")
        self.target_dropdown = W.Dropdown(options=["utility"] + self.project.outcome_names, value="utility", description="Model target")
        self.model_dropdown = W.Dropdown(options=["extra_trees", "random_forest", "hist_gradient_boosting", "staged_linear_ridge", "staged_spline_ridge", "small_mlp", "sparse_symbolic"], value="extra_trees", description="Explain model")
        self.btn_compare_models = W.Button(description="Compare models", button_style="info")
        self.btn_shap = W.Button(description="SHAP / importance", button_style="")
        self.btn_symbolic = W.Button(description="Symbolic equation", button_style="")
        self.export_best_after_compare = W.Checkbox(value=False, description="Export best CV model after compare", indent=False, layout=W.Layout(width="260px"))
        self.export_model_name = W.Text(value="doebayesopt_model.joblib", description="Model file", layout=W.Layout(width="45%"))
        self.btn_export_model = W.Button(description="Export selected model", button_style="success", icon="download")
        self.btn_validate.on_click(self._on_validate); self.btn_first.on_click(self._on_first); self.btn_load.on_click(self._on_load); self.btn_next.on_click(self._on_next); self.btn_save.on_click(self._on_save)
        self.btn_compare_models.on_click(self._on_compare_models); self.btn_shap.on_click(self._on_shap); self.btn_symbolic.on_click(self._on_symbolic); self.btn_export_model.on_click(self._on_export_model)

        self.widget = W.VBox([
            W.HTML("<h2>SPRI DOE interactive project designer</h2>"), self.name, self.description,
            W.HBox([self.batch_size, self.n_generations, self.pool_size, self.n_exploratory, self.random_state]),
            W.HBox([self.output_dir, self.autosave]),
            W.HTML("<i>Outputs are saved under the selected folder. Relative file paths are resolved inside that folder.</i>"),
            W.HTML("<b>1. Parameters</b>: edit boundaries, quantized/continuous mode, hard-to-change batch settings, expected optima, and cost/time slopes directly in the table."), self.param_table.widget,
            W.HTML("<b>2. Interaction terms</b>: choose pairwise interactions to display and carry in the staged model specification."), self.interaction_table.widget,
            W.HTML("<b>3. Outcomes</b>: assays/readouts. Missing values in results are allowed."), self.outcome_table.widget,
            W.HTML("<b>4. Utility function</b>: examples are identity, log1p, negative, penalty_low. Use negative weights for penalties."), self.utility_table.widget,
            W.HBox([self.btn_validate, self.btn_first, self.btn_load, self.btn_next, self.btn_save]),
            W.HBox([self.target_dropdown, self.model_dropdown, self.btn_compare_models, self.btn_shap, self.btn_symbolic]),
            W.HBox([self.export_best_after_compare, self.export_model_name, self.btn_export_model]),
            W.HBox([self.results_upload, self.results_path, self.save_path]), self.assay_format_note, self.status, self.saved_files_box, self.tabs,
        ])
        self._refresh_formula_and_summary(self.project)

    def _parameter_names_from_table(self) -> list[str]:
        ptab = self.param_table.to_dataframe()
        return [str(x).strip() for x in ptab.get('name', []) if not _is_blank(x)]

    def _read_tables(self):
        return self.param_table.to_dataframe(), self.outcome_table.to_dataframe(), self.utility_table.to_dataframe()

    def _current_project(self) -> DOEProject:
        ptab, otab, utab = self._read_tables()
        self.interaction_table.update_names(self._parameter_names_from_table(), self.interaction_table.selected_pairs())
        self.project = project_from_tables(name=self.name.value, description=self.description.value, batch_size=self.batch_size.value, n_generations=self.n_generations.value, candidate_pool_size=self.pool_size.value, n_exploratory=self.n_exploratory.value, random_state=self.random_state.value, parameter_table=ptab, outcome_table=otab, utility_table=utab, interaction_pairs=self.interaction_table.selected_pairs())
        return self.project

    def _refresh_formula_and_summary(self, project: DOEProject):
        from IPython.display import display, Markdown
        formulas = build_formula_blocks(project)
        if hasattr(self, "target_dropdown"):
            opts = ["utility"] + project.outcome_names
            current = self.target_dropdown.value if self.target_dropdown.value in opts else "utility"
            self.target_dropdown.options = opts
            self.target_dropdown.value = current
        with self.summary_out:
            self.summary_out.clear_output()
            summary = pd.DataFrame({
                'field': ['parameters', 'flexible_parameters', 'outcomes', 'utility_terms', 'interaction_terms', 'batch_size', 'n_generations', 'candidate_pool_size'],
                'value': [len(project.parameters), sum(p.is_flexible for p in project.parameters), len(project.outcomes), len(project.utility_terms), len(project.interaction_terms), project.batch_size, project.n_generations, project.candidate_pool_size]
            })
            display(summary)
            display(pd.DataFrame([p.__dict__ for p in project.parameters]))
            if project.interaction_terms:
                display(pd.DataFrame(project.interaction_terms, columns=['param_a', 'param_b']))
            display(pd.DataFrame([o.__dict__ for o in project.outcomes]))
            display(pd.DataFrame([u.__dict__ for u in project.utility_terms]))
        with self.formula_out:
            self.formula_out.clear_output()
            from IPython.display import Math
            display(Markdown("### Python code"))
            display(Markdown(f"```python\n{formulas['python']}\n```"))
            display(Markdown("### LaTeX"))
            for block in formulas['latex'].split("\n\n"):
                block = block.strip()
                if block:
                    display(Math(block))

    def _refresh_plots(self, project: DOEProject, df: pd.DataFrame | None = None):
        from IPython.display import display, Markdown
        with self.plot_out:
            self.plot_out.clear_output()
            if df is None or len(df) == 0:
                display(Markdown("_No DOE or result table available yet. Generate a batch first._"))
                return

            numeric = [p.name for p in project.parameters if p.kind in {'continuous', 'integer'} and p.name in df.columns]
            utility_col = 'expected_utility' if 'expected_utility' in df.columns else ('utility' if 'utility' in df.columns else None)
            expected_outcome_cols = [
                c for c in df.columns
                if c.startswith('expected_') and c != 'expected_utility' and pd.api.types.is_numeric_dtype(df[c])
            ]

            # Pairwise parameter plot using all numeric optimized variables.
            try:
                import matplotlib.pyplot as plt
                fig = pairwise_utility_figure(
                    df,
                    numeric,
                    utility_col=utility_col or 'expected_utility',
                    max_parameters=None,
                    figsize_per_panel=1.35,
                    project=project,
                    upper_mode='conditional',
                    title='Optimized parameter space and conditional pairwise utility surfaces',
                )
                display(fig)
                plt.close(fig)
            except Exception as exc:
                display(Markdown(f"Pairwise parameter plot failed: `{exc}`"))

            # Pairwise expected-outcome plot to visualize how expected outcomes co-vary.
            if len(expected_outcome_cols) >= 2:
                try:
                    import matplotlib.pyplot as plt
                    fig2 = pairwise_utility_figure(
                        df,
                        expected_outcome_cols,
                        utility_col=utility_col or 'expected_utility',
                        max_parameters=None,
                        figsize_per_panel=1.45,
                        project=None,
                        upper_mode='interpolated',
                        title='Expected outcomes and pairwise expected-utility relationships',
                    )
                    display(fig2)
                    plt.close(fig2)
                except Exception as exc:
                    display(Markdown(f"Pairwise expected-outcome plot failed: `{exc}`"))

            # Optional interactive hvplot summaries. Render through holoviews renderer so
            # the notebook does not show the raw HoloViews object representation.
            try:
                import hvplot.pandas  # noqa: F401
                import holoviews as hv
                hv.extension('bokeh')
                renderer = hv.renderer('bokeh')
                if len(numeric) >= 2:
                    c1, c2 = numeric[:2]
                    obj = df.hvplot.scatter(
                        x=c1, y=c2, c=utility_col,
                        title='Sampled space', width=500, height=380,
                        hover_cols=[c for c in project.parameter_names if c in df.columns],
                    )
                    display(renderer.get_plot(obj).state)
                    surface = make_surface_dataframe(project, c1, c2, n=45)
                    if len(surface):
                        surf = surface.hvplot.scatter(
                            x=c1, y=c2, c='expected_utility',
                            title=f'Expected utility surface: {c1} vs {c2}',
                            width=500, height=380,
                        )
                        display(renderer.get_plot(surf).state)
            except Exception as exc:
                display(Markdown(f"Interactive hvplot display failed: `{exc}`"))

            try:
                import arviz as az
                import matplotlib.pyplot as plt
                if utility_col is not None:
                    arr = pd.to_numeric(df[utility_col], errors='coerce').dropna().to_numpy(dtype=float)
                    arr = arr[np.isfinite(arr)]
                    if len(arr):
                        fig, ax = plt.subplots(figsize=(6, 3))
                        try:
                            az.plot_kde(arr, ax=ax)
                        except Exception:
                            ax.hist(arr, bins=min(30, max(8, int(np.sqrt(len(arr))))), density=True, alpha=0.7)
                        ax.set_title(f'Distribution: {utility_col}')
                        ax.set_xlabel(utility_col)
                        display(fig)
                        plt.close(fig)
            except Exception as exc:
                display(Markdown(f"Utility distribution plot failed: `{exc}`"))

    def _show_table(self, df: pd.DataFrame, title: str):
        from IPython.display import display, Markdown
        with self.preview_out:
            self.preview_out.clear_output()
            display(Markdown(f"### {title}"))
            display(df)

    def _set_busy(self, busy: bool, message: str = ""):
        """Disable action buttons and show a running/locked status indicator."""
        buttons = [
            self.btn_validate,
            self.btn_first,
            self.btn_load,
            self.btn_next,
            self.btn_save,
            self.btn_compare_models,
            self.btn_shap,
            self.btn_symbolic,
            self.btn_export_model,
        ]
        for btn in buttons:
            btn.disabled = busy
        if busy:
            # FontAwesome icon name; the notebook front-end renders this as a spinner.
            for btn in buttons:
                btn.icon = "lock"
            self.status.value = (
                "<b style='color:#1f77b4'>🔒 Running:</b> "
                + (message or "working")
                + " &nbsp; <span style='font-size:18px'>⏳</span>"
            )
        else:
            for btn in buttons:
                btn.icon = ""

    def _run(self, fn, message: str = "working"):
        self._set_busy(True, message=message)
        try:
            fn()
        except Exception:
            with self.preview_out:
                self.preview_out.clear_output()
                print(traceback.format_exc())
            self.status.value = "<b style='color:red'>Action failed.</b> See the Tables tab for traceback."
        finally:
            self._set_busy(False)

    def _on_validate(self, _):
        def work():
            project = self._current_project()
            self._refresh_formula_and_summary(project)
            self.status.value = f"<b style='color:green'>Project validated:</b> {len(project.parameters)} parameters, {len(project.outcomes)} outcomes"
            self._maybe_autosave(project)
            with self.preview_out:
                self.preview_out.clear_output()
                print("Project validated. See the Summary and Formulas tabs.")
        self._run(work, message="validating project")

    def _on_first(self, _):
        def work():
            project = self._current_project()
            pool = GenericCandidateGenerator(project).sample(project.candidate_pool_size, method='sobol')
            design = GenericCostAwareDOptimalDesign(project, n_select=project.batch_size).fit_select(pool)
            self.designs[0] = design
            saved = [self._autosave_dataframe(design, 'generation_000_first_DOE.csv')] if self.autosave.value else []
            self._refresh_formula_and_summary(project); self._show_table(design, 'Generation 0 DOE'); self._refresh_plots(project, design)
            self.status.value = f"<b style='color:green'>Generated generation 0 DOE:</b> {len(design)} samples"
            self._maybe_autosave(project, saved)
        self._run(work, message="generating first DOE")

    def _combined_design_table(self) -> pd.DataFrame:
        """Concatenate generated designs for result-table merging."""
        if not self.designs:
            return pd.DataFrame()
        return pd.concat([d.copy() for _, d in sorted(self.designs.items())], ignore_index=True)

    def _prepare_assay_results(self, raw: pd.DataFrame, project: DOEProject) -> pd.DataFrame:
        """Merge assay-only CSVs with generated design tables when needed.

        Accepted formats
        ----------------
        1. Complete table: contains protocol parameter columns plus assay columns.
        2. Assay-only table: contains generation and either sample or well, plus assay columns.
           This is merged with generated design tables before computing utility.
        """
        df = raw.copy()
        param_cols = [c for c in project.parameter_names if c in df.columns]
        if len(param_cols) == len(project.parameter_names):
            return df
        designs = self._combined_design_table()
        if designs.empty:
            missing = [c for c in project.parameter_names if c not in df.columns]
            raise ValueError(
                "The assay CSV lacks protocol parameter columns and no generated design is available for merging. "
                "Either load a complete results table or first generate the DOE. Missing parameter columns: "
                + ", ".join(missing[:8])
            )
        keys = []
        if "generation" in df.columns and "generation" in designs.columns:
            keys.append("generation")
        elif "batch_id" in df.columns and "batch_id" in designs.columns:
            keys.append("batch_id")
        if "sample" in df.columns and "sample" in designs.columns:
            keys.append("sample")
        elif "sample_id" in df.columns and "sample_id" in designs.columns:
            keys.append("sample_id")
        elif "well" in df.columns and "well" in designs.columns:
            keys.append("well")
        if not keys:
            raise ValueError(
                "Assay-only CSVs must include columns that identify generated design rows: "
                "prefer generation + sample, or generation + well."
            )
        merge_cols = list(dict.fromkeys(keys + project.parameter_names + [
            "estimated_total_cost", "estimated_time_min", "estimated_reagent_cost", "batch_role", "well"
        ]))
        merge_cols = [c for c in merge_cols if c in designs.columns]
        out = df.merge(designs[merge_cols], on=keys, how="left", suffixes=("", "_design"))
        missing_after = [c for c in project.parameter_names if c not in out.columns or out[c].isna().all()]
        if missing_after:
            raise ValueError(
                "Assay CSV could not be matched to generated design rows. Check generation/sample/well values. "
                "Still missing parameter columns: " + ", ".join(missing_after[:8])
            )
        return out

    def assay_template(self, generation: int = 0) -> pd.DataFrame:
        """Return an assay-entry template for a generated design."""
        if generation not in self.designs:
            raise ValueError(f"Generation {generation} has not been generated yet.")
        project = self._current_project()
        design = self.designs[generation]
        cols = ["generation", "sample", "well"] + project.outcome_names
        out = pd.DataFrame(index=design.index)
        for c in cols:
            if c in design.columns:
                out[c] = design[c]
            else:
                out[c] = np.nan
        return out

    def _on_load(self, _):
        def work():
            df = None
            if self.results_upload.value:
                uploaded = next(iter(self.results_upload.value.values())) if isinstance(self.results_upload.value, dict) else self.results_upload.value[0]
                content = uploaded['content'] if isinstance(uploaded, dict) else uploaded.content
                df = pd.read_csv(BytesIO(content))
            elif self.results_path.value.strip():
                df = pd.read_csv(self.results_path.value.strip())
            if df is None:
                raise ValueError('Upload a CSV or provide a CSV path.')
            project = self._current_project()
            df = self._prepare_assay_results(df, project)
            df['utility'] = ProjectUtilityScorer(project).score(df)
            self.results = df
            saved = [self._autosave_dataframe(df, 'assay_results_with_utility.csv')] if self.autosave.value else []
            self._show_table(df, 'Loaded assay results')
            self._refresh_plots(project, pd.concat([df, expected_outcomes_dataframe(project, df)], axis=1))
            self.status.value = f"<b style='color:green'>Loaded results:</b> {len(df)} rows; NaNs allowed"
            self._maybe_autosave(project, saved)
        self._run(work, message="loading assay results")

    def _on_next(self, _):
        def work():
            if self.results.empty:
                raise ValueError('Load observed assay results before proposing the next batch.')
            project = self._current_project()
            if 'utility' not in self.results:
                self.results['utility'] = ProjectUtilityScorer(project).score(self.results)
            pool = GenericCandidateGenerator(project).sample(project.candidate_pool_size, method='sobol')
            nxt = GenericCostAwareGPSampler(project).fit_select(self.results, pool, utility_col='utility')
            gen = int(nxt['generation'].iloc[0]); self.designs[gen] = nxt
            saved = [self._autosave_dataframe(nxt, f'generation_{gen:03d}_next_batch.csv')] if self.autosave.value else []
            self._show_table(nxt, f'Generation {gen} next batch')
            self._refresh_plots(project, nxt)
            self.status.value = f"<b style='color:green'>Proposed generation {gen}:</b> {len(nxt)} samples"
            self._maybe_autosave(project, saved)
        self._run(work, message="proposing next batch")

    def _diagnostic_dataframe(self) -> pd.DataFrame:
        """Return observed results for diagnostics, or generated design if it already has utility."""
        if not self.results.empty:
            return self.results.copy()
        if self.designs:
            df = pd.concat([d.copy() for _, d in sorted(self.designs.items())], ignore_index=True)
            if "utility" not in df and "expected_utility" in df:
                df = df.rename(columns={"expected_utility": "utility"})
            return df
        raise ValueError("Load assay results or generate a DOE before running model diagnostics.")

    def _target_for_diagnostics(self, df: pd.DataFrame) -> str:
        target = self.target_dropdown.value
        if target not in df:
            if target != "utility" and f"expected_{target}" in df:
                df[target] = df[f"expected_{target}"]
            elif target == "utility" and "expected_utility" in df:
                df["utility"] = df["expected_utility"]
            elif target == "utility":
                project = self._current_project()
                df["utility"] = ProjectUtilityScorer(project).score(df)
        if target not in df or pd.to_numeric(df[target], errors="coerce").notna().sum() < 5:
            raise ValueError(f"Target {target!r} is unavailable or has fewer than five non-missing values.")
        return target

    def _on_compare_models(self, _):
        def work():
            from IPython.display import display, Markdown
            project = self._current_project()
            df = self._diagnostic_dataframe()
            target = self._target_for_diagnostics(df)
            diag = ModelDiagnostics(project)
            summary, pred = diag.compare_cv(df, target_col=target, n_splits=5, n_repeats=3, group_col="generation" if "generation" in df and df["generation"].nunique() > 1 else None)
            saved = []
            if self.autosave.value:
                saved.append(self._autosave_dataframe(summary, f"model_cv_summary_{target}.csv"))
                saved.append(self._autosave_dataframe(pred, f"model_cv_predictions_{target}.csv"))
            exported = None
            if self.export_best_after_compare.value and len(summary):
                best_model = str(summary.sort_values("rmse_mean", na_position="last").iloc[0]["model"])
                path = self._resolve_output_path(f"best_cv_model_{best_model}_{target}.joblib")
                exported = diag.export_model(df, target_col=target, model_name=best_model, output_path=path)
                saved.extend(Path(v) for v in exported.values())
            with self.diagnostics_out:
                self.diagnostics_out.clear_output()
                display(Markdown(f"### Repeated CV model comparison for `{target}`"))
                display(summary)
                display(Markdown("Lower RMSE/MAE and higher Spearman/top-k recall indicate better optimization-relevant prediction."))
                try:
                    import matplotlib.pyplot as plt
                    if len(pred):
                        fig, ax = plt.subplots(figsize=(6, 5))
                        for m, sub in pred.groupby("model"):
                            ax.scatter(sub["y_true"], sub["y_pred"], s=12, alpha=0.45, label=m)
                        ax.set_xlabel("observed")
                        ax.set_ylabel("CV predicted")
                        ax.set_title(f"Observed vs CV-predicted {target}")
                        ax.legend(fontsize=7, ncol=2)
                        display(fig)
                        plt.close(fig)
                except Exception as exc:
                    display(Markdown(f"Prediction plot failed: `{exc}`"))
                if exported:
                    display(Markdown("### Exported best CV model"))
                    display(pd.DataFrame([exported]))
            self.status.value = f"<b style='color:green'>Model comparison complete:</b> target {target}"
            self._maybe_autosave(project, saved)
        self._run(work, message="comparing predictive models")

    def _on_shap(self, _):
        def work():
            from IPython.display import display, Markdown
            project = self._current_project()
            df = self._diagnostic_dataframe()
            target = self._target_for_diagnostics(df)
            model_name = self.model_dropdown.value
            diag = ModelDiagnostics(project)
            imp = diag.shap_or_importance(df, target_col=target, model_name=model_name)
            saved = [self._autosave_dataframe(imp, f"importance_{model_name}_{target}.csv")] if self.autosave.value else []
            with self.diagnostics_out:
                self.diagnostics_out.clear_output()
                display(Markdown(f"### SHAP / importance for `{target}` using `{model_name}`"))
                display(imp)
                try:
                    import matplotlib.pyplot as plt
                    top = imp.head(15).iloc[::-1]
                    fig, ax = plt.subplots(figsize=(7, max(3, 0.28 * len(top))))
                    ax.barh(top["feature"], top["importance"])
                    ax.set_xlabel("mean |SHAP| or permutation importance")
                    ax.set_title(f"Feature importance: {model_name}")
                    display(fig)
                    plt.close(fig)
                except Exception as exc:
                    display(Markdown(f"Importance plot failed: `{exc}`"))
                display(Markdown("SHAP explains the fitted predictive model, not the true chemistry; use it together with CV performance and stability."))
            self.status.value = f"<b style='color:green'>Importance analysis complete:</b> {model_name} / {target}"
            self._maybe_autosave(project, saved)
        self._run(work, message="computing SHAP / feature importance")

    def _on_symbolic(self, _):
        def work():
            from IPython.display import display, Markdown
            project = self._current_project()
            df = self._diagnostic_dataframe()
            target = self._target_for_diagnostics(df)
            diag = ModelDiagnostics(project)
            model, eq, coef = diag.symbolic_model(df, target_col=target)
            out = pd.DataFrame({"target": [target], "equation": [eq], "model": [repr(model)]})
            saved = []
            if self.autosave.value:
                saved.append(self._autosave_dataframe(out, f"symbolic_equation_{target}.csv"))
                saved.append(self._autosave_dataframe(coef, f"symbolic_coefficients_{target}.csv"))
            with self.diagnostics_out:
                self.diagnostics_out.clear_output()
                display(Markdown(f"### Sparse symbolic-style model for `{target}`"))
                display(Markdown(f"```text\n{target} ≈ {eq}\n```"))
                display(Markdown("#### Selected terms"))
                display(coef)
                display(Markdown("#### Fitted sklearn model"))
                display(Markdown(f"```python\n{repr(model)}\n```"))
                display(Markdown("This is a conservative sklearn/Lasso symbolic-style equation, not unrestricted genetic-programming symbolic regression."))
            self.status.value = f"<b style='color:green'>Symbolic-style equation fit:</b> {target}"
            self._maybe_autosave(project, saved)
        self._run(work, message="fitting symbolic-style model")

    def _on_export_model(self, _):
        def work():
            from IPython.display import display, Markdown
            project = self._current_project()
            df = self._diagnostic_dataframe()
            target = self._target_for_diagnostics(df)
            model_name = self.model_dropdown.value
            diag = ModelDiagnostics(project)
            path = self._resolve_output_path(self.export_model_name.value or f"doebayesopt_{model_name}_{target}.joblib")
            exported = diag.export_model(df, target_col=target, model_name=model_name, output_path=path)
            self._record_saved(*[Path(v) for v in exported.values()])
            with self.diagnostics_out:
                self.diagnostics_out.clear_output()
                display(Markdown(f"### Exported `{model_name}` model for `{target}`"))
                display(pd.DataFrame([exported]))
                display(Markdown("Load later with `joblib.load(<model path>)`. The JSON sidecar stores the project and parameter metadata."))
            self.status.value = f"<b style='color:green'>Exported model:</b> {exported['model']}"
        self._run(work, message="exporting fitted model")

    def _on_save(self, _):
        def work():
            project = self._current_project()
            if not self.designs:
                raise ValueError('No designs generated yet.')
            ds = project_to_dataset(project, self.designs, self.results if not self.results.empty else None)
            path = self._resolve_output_path(self.save_path.value)
            save_project_dataset(ds, str(path))
            self._record_saved(path)
            self.status.value = f"<b style='color:green'>Saved xarray Dataset:</b> {path}"
            self._show_table(ds.to_dataframe().reset_index().head(50), 'xarray Dataset preview (first 50 rows)')
        self._run(work, message="saving xarray Dataset")

    def display(self):
        from IPython.display import display
        display(self.widget)
        return self


def launch_widgets(project: DOEProject | None = None) -> SPRIDOEWidgetsApp:
    return SPRIDOEWidgetsApp(project).display()
