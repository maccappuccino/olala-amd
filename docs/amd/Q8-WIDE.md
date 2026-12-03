# RDNA4 Q8_0 Wide INT8 Decode

OLALA AMD Community ROCm Native Port

## Status

Experimental optimization for AMD RDNA4 gfx1201.

The existing BF16 implementation remains unchanged.
The Wide INT8 path is disabled by default.

## Implementation

- Dedicated single-token Q8_0 GEMV kernels.
- Native INT8 vector dot products.
- FP32 activation block scales.
- FP32 accumulation and reduction.
- Private 36-byte activation blocks.
- Direct indexed MoE access.
- Four waves per workgroup.
- Four cooperating lanes per Q8 block.
- Original backend fallback for unsupported configurations.

Enable the experimental path with:

    export OLALA_HIP_Q8_WIDE=1

Disable it with:

    export OLALA_HIP_Q8_WIDE=0

The implementation does not introduce a new GGUF format.
It does not use FP8 or FP8 WMMA instructions.

## Validated hardware

- AMD Radeon AI PRO R9700, 32 GB
- RDNA4 gfx1201, wave32
- AMD ROCm 7.1
- Linux
- AMD Ryzen 9 7945HX3D

The integrated GPU was explicitly excluded during final
performance validation.

Other AMD architectures have not been validated.

## Benchmark protocol

Model: Olala-v1.0-mini-7A1B-q8_0-safe2.gguf

    llama-bench -m MODEL -ngl 999 \
        -p 128,512,1024,2048 -n 128 \
        -b 2048 -ub 512 -r 5

The final Q8_0 comparison used an ABBA sequence.
All reported throughput values are tokens per second.

## Final Q8_0 performance

F0: original MMQ dispatch, HIP Graphs disabled.
G1: Wide INT8 dispatch, HIP Graphs enabled.

| Test | F0 | G1 | Change |
|---|---:|---:|---:|
| pp128 | 3671.070 | 3651.080 | -0.545% |
| pp512 | 6622.745 | 6578.050 | -0.675% |
| pp1024 | 6564.445 | 6456.180 | -1.649% |
| pp2048 | 6474.770 | 6442.885 | -0.492% |
| tg128 | 87.240 | 98.845 | +13.302% |

HIP Graphs increased observed prefill variability.
All mean prefill differences remained below 2%.

## HIP Graphs comparison

Independent four-mode benchmark:

| Mode | Wide INT8 | HIP Graphs | tg128 |
|---|---|---|---:|
| F0 | OFF | OFF | 85.525 |
| F1 | ON | OFF | 94.205 |
| G0 | OFF | ON | 90.550 |
| G1 | ON | ON | 98.815 |

The graph-enabled build improved F1 decode throughput
by 4.894% in this benchmark.

Actual graph capture and replay coverage have not
been independently quantified.

## BF16 regression benchmark

| Test | Graphs OFF | Graphs ON | Change |
|---|---:|---:|---:|
| pp128 | 3257.010 | 3221.650 | -1.086% |
| pp512 | 6575.900 | 6522.040 | -0.819% |
| pp1024 | 6525.750 | 6422.400 | -1.584% |
| pp2048 | 6481.310 | 6430.890 | -0.778% |
| tg128 | 86.630 | 90.800 | +4.814% |

This BF16 comparison was not an ABBA campaign.

## Direct numerical audit

Wide INT8 results were compared with original MMQ
outputs using identical inputs and expert indices.

- Compared kernel calls: 14,492
- Compared FP32 elements: 43,350,260
- Bitwise different elements: 32,338,562
- Non-finite values: 0
- Global NRMSE: 2.50984785e-07
- Maximum absolute error: 2.63690948e-04

The Wide INT8 decode path is not bitwise identical
to the original MMQ implementation.

## Prefill quality validation

Dataset: 32 prompts sampled from WikiText-2.

- Token positions: 3,733
- Vocabulary size: 151,936
- Logits covered across five configurations: 2,835,885,440
- Non-finite values in distinct logits sets: 0
- Bitwise identical prefill comparisons: 128/128

Q8_0 agreement with BF16:

| Configuration | Top-1 agreement |
|---|---:|
| Original Q8_0 | 96.785427% |
| Optimized Q8_0 G1 | 96.785427% |

The sampling protocol is not an exact reproduction
of the upstream OVH evaluation.

## Generation validation

Five deterministic generation prompts produced
identical text with and without HIP Graphs when
the Wide INT8 path was enabled.

## Limitations

- Exhaustive end-to-end decode logits comparison
  with HIP Graph replay has not been performed.
- Prefill bitwise identity does not establish
  general decode bitwise identity.
- Only gfx1201 has been validated.
- Q6_K and other quantized formats retain their
  original backend paths.
- Multi-GPU, long-context and concurrent serving
  workloads have not been validated by this campaign.
- The controlled ABBA average was 98.845 tokens/s.
- A separate hardened-build smoke test reached 100.31 tokens/s.
  This is not the sustained ABBA reference.
- The feature remains experimental and opt-in.

## Auto-tuning decision

Twelve wave/lane configurations were evaluated.
The best alternative improved throughput by 0.521%
over the original Wide INT8 configuration.

The original four-wave, four-lane configuration
was retained to avoid unnecessary complexity.

## Raw validation summaries

See the validation directory for archived numerical
and performance summaries.


## Clean build reproducibility

Validated from an independent Git clone at commit 6efc5f6bb.

| Profile | pp512 | tg128 |
|---|---:|---:|
| gfx1201 | 6613.64 | 86.79 |
| gfx1201-graphs | 6438.86 | 91.15 |
| gfx1201-q8-wide | 6693.47 | 94.42 |
| gfx1201-q8-wide-graphs | 6564.21 | 98.50 |

All four profiles passed the 3% reproducibility threshold.
Decode throughput differed by less than 0.4% from the
corresponding references.

### Backend regression tests

| Operation | Passed |
|---|---:|
| MAMBA3_MIMO | 19/19 |
| GEODESIC | 7/7 |
| MUL_MAT_ID | 946/946 |
| Total | 972/972 |

Wide INT8 was disabled during these backend regression tests.
Unsupported configurations were excluded.

### Hardened experimental dispatch

Restricted to the validated single-device gfx1201 configuration.

| Kernel | Wide disabled | Wide enabled |
|---|---:|---:|
| Original Q8_0 MMQ | 29670 | 0 |
| Wide INT8 GEMV | 0 | 29670 |
| Wide activation quantization | 0 | 29670 |

The experimental compute kernels remained unchanged.
