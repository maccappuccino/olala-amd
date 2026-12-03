# AMD port maintenance

## Objectives

Preserve the validated AMD implementation while
following the OVHai-LLM upstream repository.

Avoid repeating historical optimization campaigns
unless measurements demonstrate a new regression
or a significant optimization opportunity.

## Initial upstream reference

7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a

## Initial AMD implementation commits

| Commit | Component |
|--------|-----------|
| 1edd46c0f | Native HIP Mamba3 kernels |
| 30bc029b3 | Indexed BF16 MoE GEMM |
| cbb2dc0cf | Backend numerical tests |

The tag amd-v0.1.0-rc1 identifies the original
validated kernel checkpoint.

Subsequent commits provide build scripts, runtime
profiles and performance regression checks.

## Upstream update policy

1. Fetch the new OVH upstream revision.
2. Create an isolated integration branch.
3. Integrate the AMD commits and resolve conflicts.
4. Compile the resulting source.
5. Run backend numerical tests.
6. Compare reference system performance.
7. Check deterministic inference.
8. Update the upstream lock after successful validation.
9. Publish a new tested release.

Do not overwrite a validated release during integration.

Automated upstream integration tooling remains planned.

## Optimization policy

Keep architecture specific tuning isolated in
versioned runtime profiles where practical.

Preserve generic fallback implementations.

Do not assume RDNA4 tuning is appropriate for
RDNA2 or RDNA3.

Prefer measured improvements and numerical validation
over speculative micro optimizations.

## Future work

- Automated upstream integration
- GPU architecture detection
- RDNA2 and RDNA3 validation
- Compressed HIP fat binaries
- Expanded numerical regression automation
- CUDA compatibility testing
- Upstream pull requests
