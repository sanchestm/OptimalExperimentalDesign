from doebayesopt.validation_benchmarks import validate_initial_96, run_optimization_benchmark


def test_initial_96_validation_smoke():
    checks = validate_initial_96(pool_size=512, seed=7)
    assert checks["passed"].all()


def test_optimization_benchmark_smoke():
    out = run_optimization_benchmark(seeds=[11], generations=2, batch_size=12, pool_size=256, truth_pool_size=512, backend="sklearn")
    assert {"BO", "random", "OFAT"}.issubset(set(out.summary["method"]))
    assert out.traces["best_utility"].notna().all()
