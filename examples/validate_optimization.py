from doebayesopt.validation_benchmarks import validate_initial_96, run_optimization_benchmark

print('Initial 96 checks')
print(validate_initial_96(pool_size=4096, seed=123).to_string(index=False))

print('\nOptimization benchmark')
out = run_optimization_benchmark(
    seeds=[101, 202, 303],
    generations=3,
    batch_size=48,
    pool_size=2048,
    truth_pool_size=8192,
    backend='auto',
)
print(out.summary.to_string(index=False))
print('\nMean by method')
print(out.summary.groupby('method')[['final_best_utility', 'final_regret', 'normalized_regret']].mean().to_string())
print('\nTrace means')
print(out.traces.groupby(['method', 'generation'])[['best_utility', 'regret']].mean().reset_index().to_string(index=False))
