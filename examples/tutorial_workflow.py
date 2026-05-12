"""Minimal programmatic tutorial for doebayesopt."""
from doebayesopt import (
    default_spri_project,
    GenericCandidateGenerator,
    GenericCostAwareDOptimalDesign,
    ProjectUtilityScorer,
    ModelDiagnostics,
)

project = default_spri_project()
project.candidate_pool_size = 512
project.batch_size = 24

pool = GenericCandidateGenerator(project).sample(project.candidate_pool_size)
first = GenericCostAwareDOptimalDesign(project, n_select=project.batch_size).fit_select(pool)
print("First DOE:", first.shape)

# Toy assay outcomes, only to demonstrate API mechanics.
results = first.copy()
results["yield_ng"] = first["expected_yield_ng"]
results["delta_ct"] = first["expected_delta_ct"]
results["failed"] = first["expected_failed"]
results["impurity_score"] = first["expected_impurity_score"]
results["utility"] = ProjectUtilityScorer(project).score(results)

# Diagnostics and export.
diag = ModelDiagnostics(project)
summary, pred = diag.compare_cv(results, target_col="utility", n_splits=3, n_repeats=1)
print(summary.head())
model, equation, coef = diag.symbolic_model(results, target_col="utility")
print("Symbolic equation:", equation)
print(coef.head())
paths = diag.export_model(results, target_col="utility", model_name="extra_trees", output_path="extra_trees_utility.joblib")
print("Exported:", paths)
