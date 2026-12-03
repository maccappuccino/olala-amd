# OLALA AMD Community ROCm Native Port

A community maintained native HIP and ROCm port of
the OVHai-LLM Olala model implementation in llama.cpp.

This project aims to provide efficient AMD GPU inference,
preserve the original NVIDIA CUDA implementation,
and maintain compatibility with future OVH updates.

## v0.2.0: Wide INT8 and HIP Graphs

This release extends the native AMD RDNA4 port with experimental
Q8_0 Wide INT8 decode kernels and optional HIP Graphs.

The original BF16 kernel implementation and default build
configuration remain unchanged.

### Reproducible performance

AMD Radeon AI PRO R9700, gfx1201, ROCm 7.1, Linux.

Results reproduced from an independent Git clone:

| Profile | Model format | Prefill pp512 | Decode tg128 |
|---|---|---:|---:|
| gfx1201 | BF16 | 6613.64 | 86.79 |
| gfx1201-graphs | BF16 | 6438.86 | 91.15 |
| gfx1201-q8-wide | Q8_0 SAFE2 | 6693.47 | 94.42 |
| gfx1201-q8-wide-graphs | Q8_0 SAFE2 | 6564.21 | 98.50 |

Throughput is reported in tokens per second.

The controlled Q8_0 ABBA comparison measured 98.845 tokens/s,
a 13.302% improvement over the original Q8_0 dispatch.

A separate final smoke test reached 100.31 tokens/s.

### Build

Standard build:

    scripts/amd/build.sh

Optional HIP Graphs build:

    AMD_HIP_GRAPHS=ON scripts/amd/build.sh

Set ROCM_PATH if ROCm is installed outside /opt/rocm.

The two configurations use separate build directories.

### Run

Original BF16 profile:

    scripts/amd/run-profile.sh gfx1201 llama-cli -m /path/to/olala-bf16.gguf -ngl 999

Experimental Q8_0 Wide INT8 with HIP Graphs:

    scripts/amd/run-profile.sh gfx1201-q8-wide-graphs llama-cli -m /path/to/olala-q8_0-safe2.gguf -ngl 999

The launcher loads the validated RDNA4 tuning environment
and isolates one GPU. AMD_GPU_INDEX selects the physical GPU.

### Numerical validation

- 972/972 supported backend regression tests passed.
- 43,350,260 FP32 elements compared in the direct decode audit.
- Global decode kernel NRMSE: 2.51e-7.
- No non-finite values in the numerical audits.
- Bitwise identical prefill logits across optimized and reference paths.
- Q8_0 Top-1 agreement with BF16: 96.785427%.
- 3,733 WikiText-2 token positions evaluated.
- Five identical deterministic generations with and without HIP Graphs.

Wide INT8 and HIP Graphs remain experimental and opt-in.
Exhaustive end-to-end decode logits validation with graph
replay has not been performed.

See [Q8 Wide INT8 validation](docs/amd/Q8-WIDE.md)
for methodology, results and limitations.


## Official Olala setup guide

This AMD port complements the official OVH setup procedure.

- [Olala setup guide in this fork](docs/olala-setup.md)
- [Official OVH setup guide](https://github.com/OVHai-LLM/llama.cpp/blob/main/docs/olala-setup.md)

AMD HIP / ROCm instructions are provided in section 2d.

## Project status

Experimental community release.

Validated configuration:

- Linux x86_64
- AMD Radeon AI PRO R9700, 32 GB (RDNA4 gfx1201)
- ROCm 7.1.0
- AMD Clang 20
- AMD Ryzen 9 7945HX3D
- Approximately 30 GiB of reported GPU memory
- Olala v1.0 mini 7A1B BF16 GGUF

Other AMD architectures require additional validation.

## Native AMD optimizations

- Mamba3 MIMO recurrent kernels
- Native HIP Geodesic execution
- VGPR and WMMA optimizations
- Indexed BF16 Mixture of Experts GEMM
- Fused preparation and compact dispatch
- RDNA4 direct BF16 fragment loading
- Architecture specific runtime tuning

The validated gfx1201 runtime profile contains 47 tuning
parameters and is loaded automatically by the AMD launcher.

## Build

Requirements:

- Git
- CMake
- C and C++ build tools
- ROCm development environment
- Python 3 for validation
- A supported AMD GPU

Build with ROCm:

    ROCM_PATH=/opt/rocm scripts/amd/build.sh

For ROCm 7.1.0 installed in a versioned directory:

    ROCM_PATH=/opt/rocm-7.1.0 scripts/amd/build.sh

The default build directory is build-amd-gfx1201.

## Run

Download a compatible Olala GGUF model from the official
OVH model repository.

https://huggingface.co/OVHaiLLM

Run interactive inference:

    scripts/amd/run.sh llama-cli -m /path/to/olala.gguf -ngl 999

Run an inference server:

    scripts/amd/run.sh llama-server -m /path/to/olala.gguf -ngl 999

The launcher automatically loads the reference AMD profile.

## Benchmark

    scripts/amd/run.sh llama-bench \
        -m /path/to/olala.gguf \
        -ngl 999 \
        -p 128,512,1024,2048 \
        -n 128 \
        -b 2048 \
        -ub 512 \
        -r 3

## Validation

    scripts/amd/validate.sh /path/to/olala.gguf

The validation script reports performance relative to
the historical gfx1201 reference system.

Strict reference performance checks are optional and
intended for the original reference hardware only.

## Performance

Independent clean clone results:

| Benchmark | Tokens per second |
|-----------|------------------:|
| pp128     |           3277.59 |
| pp512     |           6575.88 |
| pp1024    |           6542.62 |
| pp2048    |           6481.36 |
| tg128     |             86.56 |

Approximately 2.97x pp512 throughput compared with the
initial AMD port on the reference system.

See docs/amd/PERFORMANCE.md for validation details.

## Architecture support

| Architecture | Target | Status |
|--------------|--------|--------|
| RDNA4 | gfx1201 | Validated |
| RDNA3 | gfx1100 | Pending |
| RDNA2 | gfx1030 | Pending |

Support for additional AMD GPU architectures and
compressed multiarchitecture binaries is planned.

## Known limitations

- Validation currently covers one gfx1201 reference system.
- Other GPU architectures are not yet validated.
- Some Geodesic configurations are unsupported.
- Quantized model coverage requires additional testing.
- CUDA compatibility has not been independently retested.
- The AMD launcher is required to load the tuned profile.
- Performance depends on hardware and model configuration.

## Original project documentation

This community port is based on the original OVH
implementation of Olala in llama.cpp.

- [Original OVH README preserved in this fork](README-OVH.md)
- [Original OVH README at the reference revision](https://github.com/OVHai-LLM/llama.cpp/blob/7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a/README.md)
- [Current official OVH repository](https://github.com/OVHai-LLM/llama.cpp)
- [Original llama.cpp project](https://github.com/ggml-org/llama.cpp)

## Upstream

This project is based on the OVH fork of llama.cpp.

https://github.com/OVHai-LLM/llama.cpp

Original llama.cpp project:

https://github.com/ggml-org/llama.cpp

The initial upstream revision and AMD checkpoint are
recorded in porting/upstream-lock.json.

See docs/amd/MAINTENANCE.md for the maintenance strategy.

## Contributing

Community contributions are welcome, especially:

- RDNA2 and RDNA3 compatibility testing
- Additional RDNA4 GPU validation
- ROCm compatibility reports
- Numerical correctness tests
- Performance regression reports
- Multiarchitecture build support
- Upstream compatibility improvements

Please include your GPU architecture, ROCm version,
model format, build configuration and benchmark results
when reporting performance.

## License and credits

The original MIT license and copyright notices are retained.

Credit to the llama.cpp and ggml contributors, the
OVHai-LLM team, and the AMD ROCm ecosystem.

This is an independent community project and is not
an official OVH or AMD distribution.
