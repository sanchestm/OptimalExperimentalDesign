from doebayesopt import default_spri_project, GenericCandidateGenerator, GenericCostAwareDOptimalDesign
from doebayesopt import project_to_dataset
from doebayesopt.utility import ProjectUtilityScorer
import pandas as pd


def test_generic_project_dataset_smoke():
    p = default_spri_project()
    p.batch_size = 6
    p.candidate_pool_size = 64
    pool = GenericCandidateGenerator(p).sample(64)
    design = GenericCostAwareDOptimalDesign(p, n_select=6).fit_select(pool)
    results = design.copy()
    results["generation"] = 0
    results["sample"] = range(len(results))
    results["yield_ng"] = [10, 20, None, 5, 100, 30]
    results["delta_ct"] = [1, None, 2, 0, 0.5, 1]
    results["utility"] = ProjectUtilityScorer(p).score(results)
    ds = project_to_dataset(p, {0: design}, results)
    assert ds.design_value.shape[0] == 1
    assert ds.design_value.shape[1] == 6
    assert "project_json" in ds.attrs
    assert pd.notna(results["utility"]).all()
