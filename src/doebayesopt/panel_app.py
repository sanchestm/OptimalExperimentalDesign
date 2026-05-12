"""Panel local server app for SPRI DOE project design."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import traceback

import pandas as pd

from .generic import GenericCostAwareDOptimalDesign, GenericCostAwareGPSampler
from .project import GenericCandidateGenerator, default_spri_project, project_to_dataset, save_project_dataset
from .interactive import project_from_tables, project_to_tables, build_formula_blocks, make_surface_dataframe
from .utility import ProjectUtilityScorer, expected_outcomes_dataframe
from .plots import pairwise_utility_figure
from .ml_models import ModelDiagnostics


def _interaction_df(names: list[str], pairs: list[tuple[str, str]]) -> pd.DataFrame:
    selected = {tuple(sorted(p)) for p in pairs}
    data = []
    for a in names:
        row = {'parameter': a}
        for b in names:
            row[b] = False if a == b else tuple(sorted((a, b))) in selected
        data.append(row)
    return pd.DataFrame(data)


def _pairs_from_interaction_df(df: pd.DataFrame) -> list[tuple[str, str]]:
    names = [c for c in df.columns if c != 'parameter']
    pairs = []
    for _, row in df.iterrows():
        a = row['parameter']
        for b in names:
            if a == b:
                continue
            if bool(row.get(b, False)):
                pair = tuple(sorted((a, b)))
                if pair not in pairs:
                    pairs.append(pair)
    return pairs


class PanelDOEApp:
    def __init__(self):
        import panel as pn
        pn.extension('tabulator')
        self.pn = pn
        self.project = default_spri_project()
        self.designs: dict[int, pd.DataFrame] = {}
        self.results = pd.DataFrame()
        self._build()

    def _build(self):
        pn = self.pn
        ptab, otab, utab = project_to_tables(self.project)
        self.name = pn.widgets.TextInput(name='Project name', value=self.project.name)
        self.description = pn.widgets.TextAreaInput(name='Description', value=self.project.description, height=70)
        self.batch_size = pn.widgets.IntInput(name='Sampling batch size per generation', value=self.project.batch_size, start=1, end=384)
        self.n_generations = pn.widgets.IntInput(name='Number of generations to try', value=self.project.n_generations, start=1, end=100)
        self.pool_size = pn.widgets.IntInput(name='Candidate pool size', value=self.project.candidate_pool_size, start=100, end=2_000_000)
        self.n_exploratory = pn.widgets.IntInput(name='Exploratory points per generation', value=self.project.n_exploratory, start=0, end=96)
        self.random_state = pn.widgets.IntInput(name='Random seed', value=self.project.random_state)
        self.output_dir = pn.widgets.TextInput(name='Output folder', value='doebayesopt_outputs/panel_project')
        self.result_file = pn.widgets.FileInput(name='Load experimental assay results CSV', accept='.csv')
        self.result_path = pn.widgets.TextInput(name='Or results CSV path', value='')
        self.save_path = pn.widgets.TextInput(name='Save xarray Dataset path', value='doebayesopt_project.nc')

        self.param_table = pn.widgets.Tabulator(ptab, name='Parameters', show_index=False, disabled=False, height=310, layout='fit_data_stretch')
        self.outcome_table = pn.widgets.Tabulator(otab, name='Outcomes', show_index=False, disabled=False, height=210, layout='fit_data_stretch')
        self.utility_table = pn.widgets.Tabulator(utab, name='Utility', show_index=False, disabled=False, height=190, layout='fit_data_stretch')
        self.interaction_table = pn.widgets.Tabulator(_interaction_df(self.project.parameter_names, self.project.interaction_terms), show_index=False, disabled=False, height=320, layout='fit_data_stretch')
        self.interaction_add_all = pn.widgets.Button(name='Add all interactions', button_type='success')
        self.interaction_clear = pn.widgets.Button(name='Remove all interactions')
        self.interaction_refresh = pn.widgets.Button(name='Refresh parameters')
        self.interaction_add_all.on_click(self._on_add_all_interactions)
        self.interaction_clear.on_click(self._on_clear_interactions)
        self.interaction_refresh.on_click(self._on_refresh_interactions)

        self.validate_btn = pn.widgets.Button(name='Validate project', button_type='primary')
        self.first_btn = pn.widgets.Button(name='Generate first DOE', button_type='success')
        self.load_btn = pn.widgets.Button(name='Load assay results', button_type='warning')
        self.next_btn = pn.widgets.Button(name='Propose next batch', button_type='primary')
        self.save_btn = pn.widgets.Button(name='Save xarray Dataset', button_type='light')
        self.target_select = pn.widgets.Select(name='Model target', options=['utility'] + self.project.outcome_names, value='utility')
        self.model_select = pn.widgets.Select(name='Explain model', options=['extra_trees', 'random_forest', 'hist_gradient_boosting', 'staged_linear_ridge', 'staged_spline_ridge', 'small_mlp', 'sparse_symbolic'], value='extra_trees')
        self.compare_btn = pn.widgets.Button(name='Compare models', button_type='primary')
        self.importance_btn = pn.widgets.Button(name='SHAP / importance', button_type='light')
        self.symbolic_btn = pn.widgets.Button(name='Symbolic equation', button_type='light')
        self.export_best_after_compare = pn.widgets.Checkbox(name='Export best CV model after compare', value=False)
        self.export_model_path = pn.widgets.TextInput(name='Model export file', value='doebayesopt_model.joblib')
        self.export_model_btn = pn.widgets.Button(name='Export selected model', button_type='success')
        self.validate_btn.on_click(self._on_validate)
        self.first_btn.on_click(self._on_first)
        self.load_btn.on_click(self._on_load)
        self.next_btn.on_click(self._on_next)
        self.save_btn.on_click(self._on_save)
        self.compare_btn.on_click(self._on_compare_models)
        self.importance_btn.on_click(self._on_importance)
        self.symbolic_btn.on_click(self._on_symbolic)
        self.export_model_btn.on_click(self._on_export_model)

        self.status = pn.pane.Markdown('Ready.', sizing_mode='stretch_width')
        self.preview = pn.pane.DataFrame(pd.DataFrame(), height=350, sizing_mode='stretch_width')
        self.summary = pn.pane.DataFrame(pd.DataFrame(), height=220, sizing_mode='stretch_width')
        self.formula_py = pn.pane.Markdown('', sizing_mode='stretch_width')
        self.formula_tex = pn.pane.Markdown('', sizing_mode='stretch_width')
        self.plot_pane = pn.Column(sizing_mode='stretch_width')
        self.dataset_preview = pn.pane.Markdown('', sizing_mode='stretch_width')
        self.diagnostics_table = pn.pane.DataFrame(pd.DataFrame(), height=320, sizing_mode='stretch_width')
        self.diagnostics_text = pn.pane.Markdown('', sizing_mode='stretch_width')
        self.diagnostics_plot = pn.Column(sizing_mode='stretch_width')
        self.assay_format_note = pn.pane.Markdown(
            """
### Assay results CSV format

Accepted formats:

1. **Complete results table**: protocol parameter columns plus assay columns.
2. **Assay-only table**: `generation` and either `sample` or `well`, plus assay columns. This is merged with the generated DOE table.

Common assay columns: `yield_ng`, `delta_ct`, `purity_260_230`, `purity_260_280`, `fragment_integrity`, `failed`, `impurity_score`. Missing values may be blank/NaN.
""",
            sizing_mode='stretch_width',
        )

        self.view = pn.template.FastListTemplate(
            title='SPRI DOE optimizer',
            sidebar=[
                self.name, self.description, self.batch_size, self.n_generations, self.pool_size,
                self.n_exploratory, self.random_state, self.output_dir, self.result_file,
                self.result_path, self.save_path, pn.Row(self.validate_btn, self.first_btn),
                pn.Row(self.load_btn, self.next_btn), self.save_btn,
                self.target_select, self.model_select, pn.Row(self.compare_btn, self.importance_btn), self.symbolic_btn,
                self.export_best_after_compare, self.export_model_path, self.export_model_btn,
                self.status,
            ],
            main=[
                pn.pane.Markdown('# Interactive cost-aware DOE + Bayesian optimization'),
                pn.Tabs(
                    ('Parameters', pn.Column(self.param_table)),
                    ('Interactions', pn.Column(pn.Row(self.interaction_add_all, self.interaction_clear, self.interaction_refresh), self.interaction_table)),
                    ('Outcomes', pn.Column(self.outcome_table)),
                    ('Utility', pn.Column(self.utility_table)),
                    ('Summary', pn.Column(self.summary)),
                    ('Formulas', pn.Column(pn.pane.Markdown('### Python code'), self.formula_py, pn.pane.Markdown('### LaTeX'), self.formula_tex)),
                    ('Tables', pn.Column(self.assay_format_note, self.preview, self.dataset_preview)),
                    ('Plots', self.plot_pane),
                    ('Model diagnostics', pn.Column(self.diagnostics_text, self.diagnostics_table, self.diagnostics_plot)),
                    dynamic=True,
                ),
            ],
        )
        self._refresh_summary_and_formulas(self.project)

    def _param_names_from_table(self):
        df = self.param_table.value.copy()
        if 'name' not in df:
            return []
        return [str(x).strip() for x in df['name'] if str(x).strip()]

    def _tables(self):
        return self.param_table.value.copy(), self.outcome_table.value.copy(), self.utility_table.value.copy()

    def _current_project(self):
        ptab, otab, utab = self._tables()
        self.interaction_table.value = _interaction_df(self._param_names_from_table(), _pairs_from_interaction_df(self.interaction_table.value.copy()))
        self.project = project_from_tables(name=self.name.value, description=self.description.value, batch_size=self.batch_size.value, n_generations=self.n_generations.value, candidate_pool_size=self.pool_size.value, n_exploratory=self.n_exploratory.value, random_state=self.random_state.value, parameter_table=ptab, outcome_table=otab, utility_table=utab, interaction_pairs=_pairs_from_interaction_df(self.interaction_table.value.copy()))
        return self.project

    def _safe(self, fn):
        try:
            fn()
        except Exception:
            self.status.object = '### Error\n```\n' + traceback.format_exc() + '\n```'

    def _refresh_summary_and_formulas(self, p):
        opts = ['utility'] + p.outcome_names
        if hasattr(self, 'target_select'):
            current = self.target_select.value if self.target_select.value in opts else 'utility'
            self.target_select.options = opts
            self.target_select.value = current
        self.summary.object = pd.DataFrame({'field': ['parameters', 'outcomes', 'utility_terms', 'interaction_terms', 'batch_size'], 'value': [len(p.parameters), len(p.outcomes), len(p.utility_terms), len(p.interaction_terms), p.batch_size]})
        formulas = build_formula_blocks(p)
        self.formula_py.object = f"```python\n{formulas['python']}\n```"
        self.formula_tex.object = "\n\n".join([f"$$\n{block.strip()}\n$$" for block in formulas['latex'].split("\n\n") if block.strip()])

    def _refresh_plots(self, p, df):
        self.plot_pane.clear()
        numeric = [pp.name for pp in p.parameters if pp.kind in {'continuous', 'integer'} and pp.name in df.columns]
        utility_col = 'expected_utility' if 'expected_utility' in df.columns else ('utility' if 'utility' in df.columns else None)
        expected_outcome_cols = [
            c for c in df.columns
            if c.startswith('expected_') and c != 'expected_utility' and pd.api.types.is_numeric_dtype(df[c])
        ]
        try:
            import matplotlib.pyplot as plt
            fig = pairwise_utility_figure(
                df, numeric, utility_col=utility_col or 'expected_utility',
                max_parameters=None, figsize_per_panel=1.35, project=p, upper_mode='conditional',
                title='Optimized parameter space and conditional pairwise utility surfaces',
            )
            self.plot_pane.append(self.pn.pane.Matplotlib(fig, tight=True))
            plt.close(fig)
        except Exception as exc:
            self.plot_pane.append(self.pn.pane.Markdown(f'Pairwise utility plot failed: `{exc}`'))

        if len(expected_outcome_cols) >= 2:
            try:
                import matplotlib.pyplot as plt
                fig2 = pairwise_utility_figure(
                    df, expected_outcome_cols, utility_col=utility_col or 'expected_utility',
                    max_parameters=None, figsize_per_panel=1.45, project=None, upper_mode='interpolated',
                    title='Expected outcomes and pairwise expected-utility relationships',
                )
                self.plot_pane.append(self.pn.pane.Matplotlib(fig2, tight=True))
                plt.close(fig2)
            except Exception as exc:
                self.plot_pane.append(self.pn.pane.Markdown(f'Pairwise expected-outcome plot failed: `{exc}`'))
        try:
            import hvplot.pandas  # noqa: F401
            import holoviews as hv
            hv.extension('bokeh')
            if len(numeric) >= 2:
                c1, c2 = numeric[:2]
                self.plot_pane.append(df.hvplot.scatter(x=c1, y=c2, c=utility_col, title='Sampled space', width=500, height=380))
                surf = make_surface_dataframe(p, c1, c2, n=45)
                self.plot_pane.append(surf.hvplot.scatter(x=c1, y=c2, c='expected_utility', title=f'Expected utility surface: {c1} vs {c2}', width=500, height=380))
        except Exception as exc:
            self.plot_pane.append(self.pn.pane.Markdown(f'hvplot failed: `{exc}`'))
        try:
            import arviz as az
            import matplotlib.pyplot as plt
            import numpy as np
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
                    self.plot_pane.append(self.pn.pane.Matplotlib(fig, tight=True))
                    plt.close(fig)
        except Exception as exc:
            self.plot_pane.append(self.pn.pane.Markdown(f'Utility distribution plot failed: `{exc}`'))

    def _on_add_all_interactions(self, event=None):
        df = self.interaction_table.value.copy()
        names = [c for c in df.columns if c != 'parameter']
        for i, a in enumerate(df['parameter']):
            for b in names:
                if a != b:
                    df.loc[df['parameter'] == a, b] = True
        self.interaction_table.value = df

    def _on_clear_interactions(self, event=None):
        df = self.interaction_table.value.copy()
        for c in df.columns:
            if c != 'parameter':
                df[c] = False
        self.interaction_table.value = df

    def _on_refresh_interactions(self, event=None):
        self.interaction_table.value = _interaction_df(self._param_names_from_table(), _pairs_from_interaction_df(self.interaction_table.value.copy()))

    def _on_validate(self, event=None):
        def work():
            p = self._current_project()
            self._refresh_summary_and_formulas(p)
            self.status.object = f'✅ Project validated: {len(p.parameters)} parameters, {len(p.outcomes)} outcomes.'
            self.preview.object = pd.DataFrame([pp.__dict__ for pp in p.parameters])
        self._safe(work)

    def _on_first(self, event=None):
        def work():
            p = self._current_project()
            pool = GenericCandidateGenerator(p).sample(p.candidate_pool_size, method='sobol')
            design = GenericCostAwareDOptimalDesign(p, n_select=p.batch_size).fit_select(pool)
            self.designs[0] = design
            self.preview.object = design
            self._refresh_summary_and_formulas(p)
            self._refresh_plots(p, design)
            self.status.object = f'✅ Generated generation 0 DOE with {len(design)} samples.'
        self._safe(work)

    def _combined_design_table(self) -> pd.DataFrame:
        if not self.designs:
            return pd.DataFrame()
        return pd.concat([d.copy() for _, d in sorted(self.designs.items())], ignore_index=True)

    def _prepare_assay_results(self, raw: pd.DataFrame, p) -> pd.DataFrame:
        df = raw.copy()
        if all(name in df.columns for name in p.parameter_names):
            return df
        designs = self._combined_design_table()
        if designs.empty:
            missing = [name for name in p.parameter_names if name not in df.columns]
            raise ValueError(
                'The assay CSV lacks protocol parameter columns and no generated design is available for merging. '
                'Either upload a complete table, or first generate a DOE and upload generation+sample/well assay results. '
                'Missing parameter columns: ' + ', '.join(missing[:8])
            )
        keys = []
        if 'generation' in df.columns and 'generation' in designs.columns:
            keys.append('generation')
        elif 'batch_id' in df.columns and 'batch_id' in designs.columns:
            keys.append('batch_id')
        if 'sample' in df.columns and 'sample' in designs.columns:
            keys.append('sample')
        elif 'sample_id' in df.columns and 'sample_id' in designs.columns:
            keys.append('sample_id')
        elif 'well' in df.columns and 'well' in designs.columns:
            keys.append('well')
        if not keys:
            raise ValueError('Assay-only CSVs must include generation + sample, or generation + well.')
        merge_cols = list(dict.fromkeys(keys + p.parameter_names + ['estimated_total_cost', 'estimated_time_min', 'estimated_reagent_cost', 'batch_role', 'well']))
        merge_cols = [c for c in merge_cols if c in designs.columns]
        out = df.merge(designs[merge_cols], on=keys, how='left', suffixes=('', '_design'))
        missing_after = [c for c in p.parameter_names if c not in out.columns or out[c].isna().all()]
        if missing_after:
            raise ValueError('Assay CSV could not be matched to generated design rows. Check generation/sample/well values. Still missing: ' + ', '.join(missing_after[:8]))
        return out

    def _on_load(self, event=None):
        def work():
            if self.result_file.value:
                df = pd.read_csv(BytesIO(self.result_file.value))
            elif self.result_path.value.strip():
                df = pd.read_csv(self.result_path.value.strip())
            else:
                raise ValueError('Upload a results CSV or provide a CSV path.')
            p = self._current_project()
            df = self._prepare_assay_results(df, p)
            df['utility'] = ProjectUtilityScorer(p).score(df)
            self.results = df
            self.preview.object = df
            self._refresh_plots(p, pd.concat([df, expected_outcomes_dataframe(p, df)], axis=1))
            n_missing = int(df.isna().sum().sum())
            self.status.object = f'✅ Loaded {len(df)} result rows. Missing values allowed; total NaNs: {n_missing}.'
        self._safe(work)

    def _on_next(self, event=None):
        def work():
            if self.results.empty:
                raise ValueError('Load assay results before proposing the next batch.')
            p = self._current_project()
            if 'utility' not in self.results:
                self.results['utility'] = ProjectUtilityScorer(p).score(self.results)
            pool = GenericCandidateGenerator(p).sample(p.candidate_pool_size, method='sobol')
            nxt = GenericCostAwareGPSampler(p).fit_select(self.results, pool, utility_col='utility')
            gen = int(nxt['generation'].iloc[0])
            self.designs[gen] = nxt
            self.preview.object = nxt
            self._refresh_plots(p, nxt)
            self.status.object = f'✅ Proposed generation {gen} with {len(nxt)} samples.'
        self._safe(work)

    def _diagnostic_dataframe(self) -> pd.DataFrame:
        if not self.results.empty:
            return self.results.copy()
        if self.designs:
            df = pd.concat([d.copy() for _, d in sorted(self.designs.items())], ignore_index=True)
            if 'utility' not in df and 'expected_utility' in df:
                df = df.rename(columns={'expected_utility': 'utility'})
            return df
        raise ValueError('Load assay results or generate a DOE before running model diagnostics.')

    def _target_for_diagnostics(self, df: pd.DataFrame) -> str:
        target = self.target_select.value
        if target not in df:
            if target != 'utility' and f'expected_{target}' in df:
                df[target] = df[f'expected_{target}']
            elif target == 'utility' and 'expected_utility' in df:
                df['utility'] = df['expected_utility']
            elif target == 'utility':
                p = self._current_project()
                df['utility'] = ProjectUtilityScorer(p).score(df)
        if target not in df or pd.to_numeric(df[target], errors='coerce').notna().sum() < 5:
            raise ValueError(f'Target {target!r} is unavailable or has fewer than five non-missing values.')
        return target

    def _on_compare_models(self, event=None):
        def work():
            p = self._current_project()
            df = self._diagnostic_dataframe()
            target = self._target_for_diagnostics(df)
            diag = ModelDiagnostics(p)
            summary, pred = diag.compare_cv(df, target_col=target, n_splits=5, n_repeats=3, group_col='generation' if 'generation' in df and df['generation'].nunique() > 1 else None)
            self.diagnostics_table.object = summary
            self.diagnostics_text.object = f'### Repeated CV model comparison for `{target}`\nLower RMSE/MAE and higher Spearman/top-k recall are better.'
            self.diagnostics_plot.clear()
            try:
                import matplotlib.pyplot as plt
                if len(pred):
                    fig, ax = plt.subplots(figsize=(6, 5))
                    for m, sub in pred.groupby('model'):
                        ax.scatter(sub['y_true'], sub['y_pred'], s=12, alpha=0.45, label=m)
                    ax.set_xlabel('observed')
                    ax.set_ylabel('CV predicted')
                    ax.set_title(f'Observed vs CV-predicted {target}')
                    ax.legend(fontsize=7, ncol=2)
                    self.diagnostics_plot.append(self.pn.pane.Matplotlib(fig, tight=True))
                    plt.close(fig)
            except Exception as exc:
                self.diagnostics_plot.append(self.pn.pane.Markdown(f'Prediction plot failed: `{exc}`'))
            self.status.object = f'✅ Model comparison complete for `{target}`.'
        self._safe(work)

    def _on_importance(self, event=None):
        def work():
            p = self._current_project()
            df = self._diagnostic_dataframe()
            target = self._target_for_diagnostics(df)
            model_name = self.model_select.value
            imp = ModelDiagnostics(p).shap_or_importance(df, target_col=target, model_name=model_name)
            self.diagnostics_table.object = imp
            self.diagnostics_text.object = f'### SHAP / importance for `{target}` using `{model_name}`'
            self.diagnostics_plot.clear()
            try:
                import matplotlib.pyplot as plt
                top = imp.head(15).iloc[::-1]
                fig, ax = plt.subplots(figsize=(7, max(3, 0.28 * len(top))))
                ax.barh(top['feature'], top['importance'])
                ax.set_xlabel('mean |SHAP| or permutation importance')
                ax.set_title(f'Feature importance: {model_name}')
                self.diagnostics_plot.append(self.pn.pane.Matplotlib(fig, tight=True))
                plt.close(fig)
            except Exception as exc:
                self.diagnostics_plot.append(self.pn.pane.Markdown(f'Importance plot failed: `{exc}`'))
            self.status.object = f'✅ Importance analysis complete for `{target}`.'
        self._safe(work)

    def _on_symbolic(self, event=None):
        def work():
            p = self._current_project()
            df = self._diagnostic_dataframe()
            target = self._target_for_diagnostics(df)
            model, eq, coef = ModelDiagnostics(p).symbolic_model(df, target_col=target)
            self.diagnostics_table.object = coef
            self.diagnostics_text.object = f"""### Sparse symbolic-style model
```text
{target} ≈ {eq}
```

### Fitted model
```python
{repr(model)}
```
This is conservative sklearn/Lasso equation discovery, not unrestricted genetic-programming symbolic regression."""
            self.diagnostics_plot.clear()
            self.status.object = f'✅ Symbolic-style equation fit for `{target}`.'
        self._safe(work)

    def _on_export_model(self, event=None):
        def work():
            p = self._current_project()
            df = self._diagnostic_dataframe()
            target = self._target_for_diagnostics(df)
            model_name = self.model_select.value
            outdir = Path(self.output_dir.value); outdir.mkdir(parents=True, exist_ok=True)
            path = Path(self.export_model_path.value)
            if not path.is_absolute():
                path = outdir / path
            exported = ModelDiagnostics(p).export_model(df, target_col=target, model_name=model_name, output_path=path)
            self.diagnostics_table.object = pd.DataFrame([exported])
            self.diagnostics_text.object = f'### Exported `{model_name}` model for `{target}`\nLoad later with `joblib.load(<model path>)`.'
            self.diagnostics_plot.clear()
            self.status.object = f'✅ Exported model to `{exported["model"]}`.'
        self._safe(work)

    def _on_save(self, event=None):
        def work():
            if not self.designs:
                raise ValueError('Generate at least one design before saving.')
            p = self._current_project()
            ds = project_to_dataset(p, self.designs, self.results if not self.results.empty else None)
            outdir = Path(self.output_dir.value); outdir.mkdir(parents=True, exist_ok=True)
            path = Path(self.save_path.value)
            if not path.is_absolute():
                path = outdir / path
            save_project_dataset(ds, path)
            self.dataset_preview.object = '```\n' + str(ds) + '\n```'
            self.status.object = f'✅ Saved xarray Dataset to `{path}`.'
        self._safe(work)

    def panel(self):
        return self.view


def create_panel_app():
    return PanelDOEApp().panel()

app = create_panel_app()

if __name__ == '__main__':
    import panel as pn
    pn.serve(app, show=True, port=5006)


def main():
    import panel as pn
    pn.serve(create_panel_app(), show=True, port=5006)
