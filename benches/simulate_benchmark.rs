use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

use credit_portfolio_model::synthetic::{self, SyntheticConfig};

/// End-to-end benchmark of `Portfolio::simulate` on synthetic portfolios
pub fn benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("simulate");
    group.sample_size(10);

    let cases = [
        // (risk factors, risk groups, borrowers)
        (20, 1_000, 2_000),
        (100, 5_000, 10_000),
    ];
    let num_trials = 2_000;

    for (k, g, b) in cases {
        let pf = synthetic::portfolio(&SyntheticConfig {
            num_risk_factors: k,
            num_risk_groups: g,
            num_borrowers: b,
            ..Default::default()
        });
        group.throughput(Throughput::Elements((num_trials * b) as u64));
        group.bench_with_input(BenchmarkId::from_parameter(format!("K{k}_B{b}")), &pf, |bench, pf| {
            bench.iter(|| pf.simulate(black_box(num_trials), 250, 0))
        });
    }
    group.finish();
}

criterion_group!(benches, benchmark);
criterion_main!(benches);
