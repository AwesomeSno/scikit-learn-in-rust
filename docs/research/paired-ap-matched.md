# Cached paired average precision: a bounded comparison

This is one synthetic, one-worker release-build study of the
`PairedAveragePrecisionBootstrap` API. It compares a cached score-order plan
with two existing weighted scalar AP calls for each paired draw. It does not
compare training quality or imply a speedup on other data.

## Inputs and checks

Both cases use the same 512 generated rows, 32 groups and 4,000 whole-group
draws per call. One case has 16 distinct score thresholds per model; the
other has 512. Each group has a positive, so all timed draws are supported.
Scores, group choices and draw multiplicities are deterministic and generated
in memory by the [profile](../../examples/paired_ap_profile.rs).

Before timing, every cached difference is compared with the two weighted
scalar calls on the same draw, within 1e-11. The largest observed absolute
differences were below 9e-16 and 5e-16, respectively. Separately, the
[rational checker](../../benchmarks/check_paired_ap.py) compared 1,024
generated cases with Python `Fraction`: 917 supported cases, including 209
exact ties, and 107 undefined cases. The Rust tests cover every one of the
[12-row fixture's](../../examples/paired_average_precision.rs) 256 draws,
3,072 additional small rational controls, signed zero and zero-weight
thresholds. They also exercise a false floating-point win on an exact tie
and a positive difference that separately rounded AP scores lose.

## Repeated draws

Each round measures both methods in alternating order, with three timed calls
per method. The table reports the median of the six per-round medians; changes
are the median of the six **paired per-round ratios**, not ratios of the
displayed medians. Each call evaluates 4,000 identical draws.

| Distinct thresholds | Scalar CPU ms | Cached CPU ms | Paired CPU change | Scalar wall ms | Cached wall ms | Paired wall change |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 139.268 | 12.270 | −91.16% | 183.874 | 14.641 | −90.22% |
| 512 | 182.217 | 36.996 | −79.41% | 214.444 | 43.936 | −79.24% |

No draw-phase round was slower on either clock. These observations apply only
to the two inputs and the compared calls. In particular, an ambiguous
floating-point sign triggers exact rational arithmetic and can cost more.

## Construction and tracked allocation

The scalar setup creates a reusable 512-element weight buffer; the cached
setup builds and retains both sorted orders. This is intentionally different
work, not a claim that the two setup functions are interchangeable.

| Thresholds | Scalar setup CPU / wall ms | Cached setup CPU / wall ms | Scalar retained bytes | Cached retained bytes | Scalar peak bytes | Cached peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 0.002 / 0.0015 | 0.078 / 0.0772 | 4,096 | 21,248 | 4,096 | 33,536 |
| 512 | 0.002 / 0.0014 | 0.0645 / 0.0653 | 4,096 | 29,184 | 4,096 | 41,472 |

The setup comparison meets the agreed >5% regression flag on both clocks,
with all six rounds slower on at least one clock. The scalar CPU samples are
near clock resolution, so the absolute overhead and additional retained
memory are more informative than their large percentage ratios.

Allocation figures are peak or retained **Rust global-allocator bytes above
the phase baseline**, not process RSS or total allocated bytes. During the
timed draw calls, the cached path recorded no additional tracked allocations
on these inputs, while the scalar path peaked at 12,288 bytes above baseline.
Other inputs, especially ones requiring exact-sign fallback, may allocate.

## Reproduce and limits

The [raw recording](paired-ap-matched-v1.jsonl) and
[source-pinned manifest](paired-ap-matched-v1-manifest.json) contain the
individual calls, hashes and environment. Their SHA-256 digests are
`d05e1467ef8ac1c568e30e1a178fbadc02a80467278f268e1170f324eb2d4b2f`
and `e0cf0f582c7a741bd05b366c50ab6f0ab51c9ddc7427a5c1815d8a391d3716cf`.
The recorded source bytes are preserved in commit
`40a1f9f27eebfc45fb7d54ee5c2b30d8cf79a4c6`; verify the source pins against
that snapshot rather than a later checkout whose sources may have changed.
The run used Rust 1.100.1 on
macOS arm64, with Rayon, OpenBLAS, OpenMP and Accelerate limited to one
thread. The one-minute load average was about 48.1 at the start and 46.1 at
the end; elapsed results deserve cautious interpretation and quieter-host
replication.

```sh
# Use a fresh path for the original source snapshot.
git worktree add --detach "$AP_PROFILE_SOURCE_DIR" 40a1f9f27eebfc45fb7d54ee5c2b30d8cf79a4c6
(
  cd "$AP_PROFILE_SOURCE_DIR"
  python benchmarks/verify_paired_ap_manifest.py \
    docs/research/paired-ap-matched-v1.jsonl docs/research/paired-ap-matched-v1-manifest.json
)

python benchmarks/validate_paired_ap_profile.py docs/research/paired-ap-matched-v1.jsonl
cargo build --release --locked --example paired_ap_profile --example paired_ap_probe
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 target/release/examples/paired_ap_profile
python benchmarks/check_paired_ap.py target/release/examples/paired_ap_probe
```

The [validator tests](../../tests/test_paired_ap_profile_validator.py) reject
missing, reordered or low-quality recordings and exercise the regression
flag. The [manifest tests](../../tests/test_paired_ap_manifest.py) reject
changed bytes, source pins, summaries and path traversal. These measurements
condition on fixed predictions and do not account for training, model
selection or uncertainty in the grouping.
