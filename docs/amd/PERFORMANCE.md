# AMD performance and numerical validation

## Reference environment

- AMD RDNA4 gfx1201
- ROCm 7.1.0
- Wave size 32
- Olala v1.0 mini 7A1B BF16
- Model size reported by llama-bench: 12.65 GiB
- Model parameters reported by llama-bench: 6.78 B
- GPU layers: 999
- Batch size: 2048
- Microbatch size: 512
- Repetitions: 3

## Performance reproducibility

| Test | Historical reference | Clean clone | Delta |
|------|---------------------:|------------:|------:|
| pp128 | 3288.22 | 3277.59 | -0.323% |
| pp512 | 6621.93 | 6575.88 | -0.695% |
| pp1024 | 6591.03 | 6542.62 | -0.734% |
| pp2048 | 6538.27 | 6481.36 | -0.870% |
| tg128 | 86.74 | 86.56 | -0.208% |

All five benchmarks passed the reference system
performance regression threshold of 3%.

The original AMD port achieved approximately
2213 tokens per second in pp512.

The optimized historical reference achieved
6621.93 tokens per second.

The independent clean clone achieved
6575.88 tokens per second.

## Runtime configuration

The gfx1201 profile contains 47 tuning parameters.

Without the complete Mamba3 and Geodesic tuning,
the clean build achieved only 2343.15 tokens per second
in pp512.

Restoring the historical environment recovered
6612.31 tokens per second.

The standalone versioned profile subsequently achieved
6575.88 tokens per second without historical OLALA
environment variables.

## Backend numerical tests

| Operation | Passed |
|-----------|-------:|
| MAMBA3_MIMO | 19/19 |
| GEODESIC | 7/7 |
| MUL_MAT_ID | 946/946 |
| Total | 972/972 |

Unsupported Geodesic configurations were skipped.
The results apply only to executed test cases.

## Direct fragment F3 audit

Historical F3 validation compared FP32 GEMM outputs
against the reference implementation.

- K384 calls: 792
- K768 calls: 792
- Total calls: 1584
- FP32 values compared: 1456164864
- Bitwise differences: 0
- Nonfinite values: 0

These results cover the tested workloads and shapes.
They do not establish correctness for all possible inputs.

## Deterministic generation

The original optimized build and independent community
build produced identical output files using:

- llama-completion
- Temperature: 0
- Seed: 42
- Context size: 2048
- Maximum generated tokens: 128
- Identical BF16 model and AMD runtime profile

Output SHA-256 for both builds:

1d27ad9a08e972739754759b3fdf4ea3fdc11383a3ffe13e1bf89df74bc605f8

Prompt:

Explain the difference between a CPU and a GPU in simple terms.

This confirms reproducibility for the tested generation.
It is not an exhaustive logits comparison.

## Validation scope

All measurements were performed on the reference
gfx1201 system.

RDNA2, RDNA3, other RDNA4 targets and CUDA require
independent validation.
