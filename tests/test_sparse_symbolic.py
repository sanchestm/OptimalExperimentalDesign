import numpy as np
from sklearn.metrics import r2_score

from doebayesopt.project import default_spri_project, GenericCandidateGenerator
from doebayesopt.ml_models import SparseSymbolicRegressor, ModelDiagnostics


def test_sparse_symbolic_regressor_fit_predict_equation():
    project = default_spri_project()
    pool = GenericCandidateGenerator(project).sample(2048, method="sobol")
    rng = np.random.default_rng(42)
    y = (
        2.0
        + 1.5 * np.log1p(pool["V_PK_uL"].astype(float))
        + 2.0 * pool["c_NaCl_M"].astype(float) * pool["r_bead"].astype(float)
        - 0.004 * (pool["t_dry_s"].astype(float) - 180.0) ** 2 / 100.0
        + 0.1 * rng.normal(size=len(pool))
    )
    df = pool.copy()
    df["utility"] = y
    train = df.sample(180, random_state=1).reset_index(drop=True)
    test = df.drop(train.index, errors="ignore").sample(80, random_state=2).reset_index(drop=True)

    model = SparseSymbolicRegressor(project, cv=3, random_state=123, max_iter=20_000)
    model.fit(train[project.parameter_names], train["utility"])
    pred = model.predict(test[project.parameter_names])

    assert pred.shape == (len(test),)
    assert np.isfinite(pred).all()
    assert r2_score(test["utility"], pred) > 0.80
    eq = model.equation(max_terms=10)
    assert isinstance(eq, str)
    assert len(eq) > 10


def test_model_diagnostics_sparse_symbolic_cv():
    project = default_spri_project()
    pool = GenericCandidateGenerator(project).sample(1024, method="sobol")
    y = (
        1.0
        + 0.03 * pool["V_PK_uL"].astype(float)
        + 1.0 * pool["c_NaCl_M"].astype(float) * pool["r_bead"].astype(float)
        - 0.001 * pool["t_dry_s"].astype(float)
    )
    df = pool.copy()
    df["utility"] = y
    df = df.sample(120, random_state=3).reset_index(drop=True)
    diag = ModelDiagnostics(
        project,
        models={"sparse_symbolic": SparseSymbolicRegressor(project, cv=3, random_state=123)},
    )
    summary, preds = diag.compare_cv(df, target_col="utility", n_splits=3, n_repeats=2)
    assert "sparse_symbolic" in summary["model"].values
    assert len(preds) > 0
    assert preds["y_pred"].notna().all()
