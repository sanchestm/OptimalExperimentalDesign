# doebayesopt

`doebayesopt` implements a constrained, cost-aware experimental design and Bayesian optimization workflow for DNA extraction / DIY SPRI bead-cleanup protocol optimization.

The package follows the updated study design:

- optimization rounds use 96 candidate protocols;
- no technical replicates during optimization;
- no Agencourt controls during optimization;
- no negative controls during optimization;
- Agencourt, AMPure, negative controls, and contamination/impurity checks are reserved for post-optimization validation.

## Install locally

```bash
cd doebayesopt
pip install -e .
```

Optional extras:

```bash
pip install -e '.[ax,optuna,dev]'
```

## Basic use

```python
from doebayesopt import ProtocolSpace, CostAwareDOptimalDesign

space = ProtocolSpace()
pool = space.sample(100_000, method="sobol")

designer = CostAwareDOptimalDesign(n_select=96)
first96 = designer.fit_select(pool)
first96.to_csv("first_96_design.csv", index=False)
```

After running the plate and adding observed outcomes:

```python
from doebayesopt import UtilityScorer, CostAwareGPSampler

observed = first96.copy()
# Add columns: yield_ng, delta_ct, failed, impurity_score, etc.
observed["utility"] = UtilityScorer().score(observed)

new_pool = space.sample(100_000, method="sobol")
sampler = CostAwareGPSampler(batch_size=96, n_exploratory=3)
next96 = sampler.fit_select(observed, new_pool)
```

## Package modules

- `config.py`: boundaries and constants.
- `candidates.py`: constrained candidate generation.
- `features.py`: sklearn preprocessing pipelines.
- `utility.py`: scalar utility and Pareto helpers.
- `doe.py`: cost-aware D/I-optimal first-plate design.
- `staged_model.py`: staged latent-state model using sklearn pipelines.
- `bo.py`: BoTorch cost-aware Bayesian optimization sampler.
- `validation.py`: post-optimization validation plan.
- `ax_optuna.py`: optional Ax and Optuna utilities.

## Interactive project builders

The package now includes both notebook and local-server interfaces for project setup and iterative optimization.

### Jupyter / ipywidgets

```python
from doebayesopt.interactive import launch_widgets
app = launch_widgets()
```

The widget app lets you edit:

1. Sampling batch size per generation and number of generations.
2. Parameter list, boundaries, fixed/flexible status, expected optimum, cost-per-unit and time-per-unit.
3. Outcome/readout definitions.
4. Utility terms, with defaults such as `log1p(yield_ng) - delta_ct - cost - time - failure - impurity`.
5. Experimental results CSV files with missing assay values allowed.
6. xarray/NetCDF project export.

### Local Panel server

```bash
panel serve -m doebayesopt.panel_app --show
```

or

```bash
python -m doebayesopt.panel_app
```

The Panel app provides editable tables for the project parameters, outcomes, and utility terms, plus buttons to generate the first DOE, load assay results, propose the next batch, and save an xarray Dataset.

### xarray project export

```python
from doebayesopt import default_spri_project, GenericCandidateGenerator, GenericCostAwareDOptimalDesign
from doebayesopt import project_to_dataset, save_project_dataset

project = default_spri_project()
pool = GenericCandidateGenerator(project).sample(100_000)
first96 = GenericCostAwareDOptimalDesign(project).fit_select(pool)

ds = project_to_dataset(project, {0: first96})
save_project_dataset(ds, "doebayesopt_project.nc")
```

The exported Dataset contains:

- `design_value(generation, sample, parameter)`
- `outcome_value(generation, sample, outcome)`
- `estimated_total_cost(generation, sample)`
- `estimated_time_min(generation, sample)`
- `utility(generation, sample)`
- `well(generation, sample)`
- `batch_role(generation, sample)`

Categorical variables are encoded as integer codes with maps stored in dataset attributes.


## Interactive dependencies

As of version 0.1.1, `ipywidgets`, `jupyterlab-widgets`, `panel`, `param`, and `bokeh` are included in the core dependencies so the notebook and local Panel apps work after a normal editable install:

```bash
pip install -e .
```

You can still request the interactive extra explicitly, which also installs the classic Notebook widget extension:

```bash
pip install -e ".[interactive]"
```

Launch the notebook widgets from Jupyter with:

```python
from doebayesopt.interactive import launch_widgets
app = launch_widgets()
```

Launch the local Panel server with:

```bash
panel serve -m doebayesopt.panel_app --show
# or
doebayesopt-panel
```

### Notebook editable table interface

The ipywidgets interface now uses editable table widgets for the parameter, outcome, and utility definitions instead of rendering CSV text. Launch it with:

```python
from doebayesopt.interactive import launch_widgets
app = launch_widgets()
```

Use **Add row** and **Delete selected** to modify the tables. Assay result CSV files can still be uploaded or loaded from a path, and missing assay values are allowed.


## v0.1.3 fix

The ipywidgets table parser now treats empty cells as missing values instead of trying to convert `""` to `float`. Categorical parameter rows can leave `low` and `high` blank, and optional numeric fields such as `fixed_value`, `threshold`, `cost_per_unit`, and `time_per_unit` are parsed safely.


### Auto-saving notebook outputs

The ipywidgets app includes an **Output folder** field and an **Auto-save after each action** checkbox.
When enabled, validation/generation/loading/proposal steps save organized files as they run:

```text
<output-folder>/
  <project>_project.json
  <project>_parameters.csv
  <project>_outcomes.csv
  <project>_utility_terms.csv
  generation_000_first_DOE.csv
  generation_001_next_batch.csv
  assay_results_with_utility.csv
  doebayesopt_project.nc
```

Relative file paths are resolved inside the selected output folder.

## Model adequacy diagnostics

Version 0.2 adds a model-diagnostics layer for checking whether the staged linear/log-linear model is adequate for prediction.

Available from the widget/Panel apps and from Python:

```python
from doebayesopt.ml_models import ModelDiagnostics

diag = ModelDiagnostics(project)
summary, predictions = diag.compare_cv(results, target_col="utility")
importance = diag.shap_or_importance(results, target_col="utility", model_name="extra_trees")
equation = diag.symbolic_equation(results, target_col="utility")
```

The default comparison includes staged linear ridge, staged spline ridge, random forest, ExtraTrees, histogram gradient boosting, a small MLP, and a sparse symbolic-style Lasso equation. SHAP is used when available, with permutation importance as a fallback.


## Tutorial

See [`docs/TUTORIAL.md`](docs/TUTORIAL.md) for a step-by-step guide to the package, ipywidgets app, Panel app, assay-result upload formats, model diagnostics, model export, and symbolic regression display.


## Quantized continuous and hard-to-change factors

Some experimental factors are scientifically continuous but operationally awkward to vary per sample. Examples include temperature, incubation time, drying time, homogenization time, centrifuge settings, and magnet time. `doebayesopt` supports this using:

- `kind = "quantized_continuous"`
- `quantization`, for example `5` °C or `30` seconds
- optional explicit `values`, for example `37,50,56,65`
- `hard_to_change = true`
- `setup_cost` and `setup_time`
- `max_unique_per_batch`

A quantized continuous parameter is still modeled as numeric, but candidate generation snaps it to valid levels. Hard-to-change factors are handled at the batch level: designs penalize adding a new level and respect `max_unique_per_batch`.

Example parameter row:

```text
name      kind                  low  high  quantization  hard_to_change  setup_time  max_unique_per_batch
temp_C    quantized_continuous  25   70    5             true            10          3
```

Generated batches include additional columns such as:

```text
estimated_batch_setup_cost
estimated_batch_setup_time_min
batch_adjusted_total_cost
batch_adjusted_time_min
hard_to_change_summary
```
