from doebayesopt.validation_misspecification import run_misspecification_benchmark, summarize_misspecification

if __name__ == "__main__":
    result = run_misspecification_benchmark(
        seeds=(11, 22, 33),
        generations=3,
        batch_size=32,
        pool_size=1024,
        truth_pool_size=8192,
        backend="sklearn",
    )
    agg = summarize_misspecification(result.summary)
    result.summary.to_csv("misspecification_summary_by_seed.csv", index=False)
    result.traces.to_csv("misspecification_traces.csv", index=False)
    agg.to_csv("misspecification_summary_aggregated.csv", index=False)
    print(agg)
