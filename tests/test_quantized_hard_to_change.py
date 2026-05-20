from doebayesopt.project import DOEProject, ParameterSpec, GenericCandidateGenerator
from doebayesopt.generic import GenericCostAwareDOptimalDesign


def test_quantized_continuous_snaps_and_batch_constraints():
    project = DOEProject(
        name="quantized test",
        batch_size=12,
        candidate_pool_size=256,
        parameters=[
            ParameterSpec(
                "temp_C",
                "quantized_continuous",
                low=25,
                high=70,
                quantization=5,
                expected_optimal=55,
                hard_to_change=True,
                setup_time=10,
                max_unique_per_batch=3,
            ),
            ParameterSpec("volume_uL", "continuous", low=0, high=100, expected_optimal=50),
        ],
        outcomes=[],
        utility_terms=[],
    )
    pool = GenericCandidateGenerator(project).sample(256)
    assert set(pool["temp_C"].unique()).issubset(set(range(25, 75, 5)))

    design = GenericCostAwareDOptimalDesign(project, n_select=12, max_candidates_per_iteration=None).fit_select(pool)
    assert len(design) == 12
    assert design["temp_C"].nunique() <= 3
    assert "estimated_batch_setup_time_min" in design
    assert "batch_adjusted_time_min" in design
    assert design["estimated_batch_setup_time_min"].iloc[0] == 10 * design["temp_C"].nunique()
