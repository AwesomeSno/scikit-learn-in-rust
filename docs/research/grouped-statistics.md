# Repeated readings: what is the independent unit?

Use a group ID to describe what two rows share. A bench can shift all its
measurements. Repeated measurements of one device should travel together
across folds. A cluster bootstrap draws a whole group at a time. These
Rust APIs are opt-in and work with the default features.

## A shared offset on each bench

`linear_model::GroupedRidge` fits a population intercept and slopes.
Supply the residual variance `v > 0`, shared intercept variance `u >= 0`
and penalty `alpha >= 0`. The error covariance for a bench with `m`
readings is `v I + u 11ᵀ`. Different benches are independent. For residuals
`r` on a bench, its contribution to the loss is

```text
sum((r - mean(r))²) / v + m * mean(r)² / (v + m * u).
```

Add `alpha * sum(slopes²)` **once**. The intercept is free. Center the
bench means with weights `m / (v + m * u)`. Dividing by group size alone
would give a different answer on unequal groups. Each feature and the
response supply one scaled deviation per reading and one scaled, centered
mean per bench. The design has `n + groups` rows. It needs no sample-by-sample
covariance matrix, even for one long bench.

For `x = [0,1,2,3]`, `y = [0,1,5,6]` and groups `[A,A,B,B]`, setting all
three parameters to one gives slope 1.30 and intercept 1.05. Setting `u`
to zero recovers ordinary Ridge at unit residual variance, slope 11/6.
At zero penalty the dense solver returns minimum-norm slopes at its
numerical rank. The returned `LinearModel` predicts new groups without
estimating their offsets. Choose variance settings using training groups
only. The [Ridge tests](../../tests/grouped_ridge.rs) also compare the
coefficients against explicit Cholesky whitening with an intercept column.

## A device disappears during observation

`survival::RiskSet::new` takes aligned durations, failure flags and strictly
increasing positive cut points. Each subject starts working at time zero.
For `(start,end]`, a failure in the interval supplies a one, and a device
still working through `end` supplies a zero. Censoring inside the interval
leaves its label unknown. Censoring at zero omits the observation; failure
at zero is invalid. Failure after the last cut gives zeros at every cut.

`rows()` yields a source index, interval index and failure flag. For the
[six sensors](../../tests/survival.rs) there are 12 records at cuts 2, 5
and 9. The usable counts are 6, 4 and 2, with one failure each. Endpoint
support is 6, 5 and 4 because earlier failures still have a known cumulative
outcome. An empty interval has `hazard() == None`. Inspect `omitted_partial`
and `omitted_observations()` before fitting. Discarding partial exposure
can bias these fractions. Kaplan–Meier uses event times and risk sets
defined at those times.

The grouped prediction example in the test splits device IDs first, fits
the feature mean and logistic model on training rows only, and predicts
all three intervals of each query in order. Only the centered reading
and horizon enter the model. Changing held-out durations to NaN leaves
the fit and predictions unchanged. `survival_curve` sums `ln(1-h)` using
`ln_1p` and evaluates cumulative failure with `exp_m1`. The observed
fractions above give survival 5/6, 5/8 and 5/16. A hazard of one makes
survival zero at that and all subsequent horizons.

## Two rankings on the same groups

`metrics::PairedAucBootstrap::new` accepts binary labels, two finite score
vectors and group IDs. The larger label is positive. Ties earn half credit.
The difference is **first minus second** over all pooled positive-negative
pairs. With `G` groups, `sample(draws, seed)` draws `G` group indices with
replacement per attempt using MT19937 and masked rejection sampling.
`resample` accepts an iterator of multiplicity vectors in the ascending
key order returned by `groups()`. Each sums to `G`. A selected group
contributes all its readings each time it is drawn.

The plan sorts each ranking once. A pass over the cached tie blocks
counts twice the wins in integers and subtracts before converting to
floating point. Storage scales with rows, groups and valid draws. The
[three-group fixture](../../tests/cluster_bootstrap.rs) has an observed
gap of +5/9 but drawing A three times gives −1/2. Its 27 ordered draws
give 23 wins, three ties and one loss. Unequal groups give 12 wins, six
ties and nine undefined draws. Single-class draws count toward attempts
and are never redrawn. Quantiles interpolate sorted valid differences
at `(valid - 1) * p`; `None` signals no valid draws. `is_degenerate()`
distinguishes that case from a constant distribution.

Treat groups as independent sampling units. The win fraction describes
sensitivity to group composition with **fixed predictions**. It excludes
training and model-selection uncertainty and has no significance-test
or competition-win interpretation.

## Rank a reference sample against an unlabeled mixture

`semi_supervised::SourceRanking::cross_fit` uses `Source::Reference` and
`Source::Pool` to learn observed membership. Pass explicit splits or make
them with `group_k_fold`. Fit all preprocessing inside the classifier
factory. Each fit excludes every evaluation group from both sources,
then optionally samples at most `pool_cap` pool rows without replacement.
Repeated fits reuse the splits and advance a seeded MT19937 stream.
The default probability columns are pool then reference. Reversing
`columns` reverses the training codes and the selected column together.

`scores` averages held-out reference votes in input order. Rows without
votes have `None`, and training with only one source is an error. Compare
`available_pool`, `sampled_pool`, `reference` and `excluded_siblings` across
fits: changing source fractions can move the scale. Fit a separate model
for new rows. The [nearest-neighbor example](../../tests/source_ranking.rs)
has source AUC 1 on training rows and on rows with a training sibling,
but 0 on disjoint groups. Every nearest other item in this example has
the opposite origin.

Interpreting the score as a ranking of latent positives needs additional
sampling assumptions. For example, [Elkan and Noto](https://cseweb.ucsd.edu/~elkan/posonly.pdf)
study positives labeled uniformly at random. A selected reference sample
can instead identify a collection site or acquisition process. No hidden
class probability is calibrated here.

## Fixed queries when local labels go missing

For one complete held-out site, create `model_selection::support::SupportPlan`
from the outer split and stable item IDs. `SupportPool::Items` reserves
specific local items. `PerClass` samples without replacement from sorted
local IDs for every class in the data. If a requested class is absent
locally, a positive budget reports the split and missing class. To allow
uneven budgets, supply the item IDs. Choose a seed per site. Fit the global model on
`train` only. Use `mask(&[0])` to reveal just class 0 from the reserved
pool for local adaptation. Hidden readings go to `withheld` and never
enter `query`. Each partition reports both rows and distinct items by class.

The [three-site example](../../tests/support_query.rs) checks all four
availability masks per site. Each query contains six readings from four
items, three readings per class. The 12 measurements share queries within
each site. For a pair of masks, pass one pair of scores per site to
`paired_sites`. It reports the equally weighted mean of first minus
second, eligible site count and IDs lacking either score. Supply `None`
for undefined AUC on a single-class query.

## Reproduce the checks

```sh
cargo test --locked --test grouped_ridge --test survival --test cluster_bootstrap \
  --test source_ranking --test support_query
cargo build --locked --release --example grouped_costs
python3 -B benchmarks/grouped_costs.py target/release/examples/grouped_costs "$OUT/grouped.jsonl"
```

Use a new output path in an existing directory on Linux or macOS.
The [driver](../../benchmarks/grouped_costs.py) launches six fresh
single-thread processes per mode, reversing mode order on alternate rounds.
Each [process](../../examples/grouped_costs.rs) times three calls on fixed
synthetic inputs. Wall time is the median of the six within-process
medians. Process CPU includes setup, all three calls and exit. Peak RSS
is the median of the six process high-water marks. The driver checks the
returned values across rounds and the paired workload checksums.

## Measured resource use

The [60 process records](grouped-costs.jsonl) come from a release build
with rustc 1.100.1 on an Apple M5 Pro. The host was busy: for example,
the six median times for the largest multi-bench fit span 37–216 ms.
Use these results to size the experiments. The timings do not establish a
portable speedup. Each process made its first call without a warm-up.

| Work per call | Elapsed ms, median [range] | CPU ms per process | Peak RSS MiB |
|---|---:|---:|---:|
| Ridge, 4,096 rows / 1,024 benches | 1.754 [1.196, 6.809] | 12.599 | 7.930 |
| Ridge, 16,384 / 4,096 | 10.657 [5.559, 14.622] | 27.903 | 13.086 |
| Ridge, 65,536 / 16,384 | 55.303 [36.659, 215.637] | 89.968 | 32.555 |
| Ridge, 65,536 / 1 | 40.279 [25.963, 92.959] | 71.447 | 28.672 |
| Risk rows, lazy | 1.008 [0.535, 3.055] | 14.329 | 18.742 |
| Risk rows, copy all features | 24.536 [9.277, 31.007] | 64.868 | 123.891 |
| AUC, 16 levels, cached | 106.975 [74.855, 245.775] | 127.614 | 6.602 |
| AUC, 16 levels, weighted | 655.264 [433.922, 1,747.111] | 871.497 | 6.477 |
| AUC, continuous, cached | 121.007 [88.783, 421.579] | 184.766 | 6.773 |
| AUC, continuous, weighted | 1,060.608 [991.491, 2,264.915] | 1,339.377 | 6.469 |

* Ridge uses eight features and unit penalty and variances. A single
  65,536-square covariance matrix would take 32 GiB in double precision.
  The one-bench fit peaked below 30 MiB in every round.
* Both risk-set paths expand 24,576 subjects through eight complete
  intervals and sum the first feature (4,521,144). The copy path gathers
  all 64 columns, adding 96 MiB of feature values alone. This checks the
  cost of accessing one feature before fitting a model.
* Each AUC call uses 4,096 rows from 256 groups and 2,000 paired draws.
  Both paths generate the same multiplicities with `StdRng` seeded at 42.
  One builds the plan and passes them to `resample`; the other calls
  weighted AUC twice per draw. Both include sorting the differences.
  Median differences agree within `1e-12`: 0.0122331380844 with ties and
  0.0129227638245 with continuous scores. Caching took slightly more
  peak memory in both cases.
