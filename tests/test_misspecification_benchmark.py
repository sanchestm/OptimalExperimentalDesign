from doebayesopt.validation_misspecification import run_misspecification_benchmark, summarize_misspecification


def test_misspecification_benchmark_runs_small():
    result = run_misspecification_benchmark(
        scenarios=("smooth_mild_misspecification",),
        seeds=(1,),
        generations=2,
        batch_size=8,
        pool_size=128,
        truth_pool_size=512,
        backend="sklearn",
    )
    assert not result.summary.empty
    assert not result.traces.empty
    assert {"BO", "Sobol", "OFAT"}.issubset(set(result.summary["method"]))
    agg = summarize_misspecification(result.summary)
    assert not agg.empty
