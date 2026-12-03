#include "mamba3-mimo.cuh"
#include <cstring>

#if defined(GGML_USE_HIP)
#include <cstdlib>
#include <rocprim/block/block_reduce.hpp>
#endif

// Fused Olala Mamba3-MIMO mixer core (see ggml_mamba3_mimo in ggml.h).
// semantic reference: ggml_compute_forward_mamba3_mimo (ggml/src/ggml-cpu/ops.cpp).
//
// One block per (head, seq[, chunk]). Every token step builds its own operands
// from the raw projections in shared memory (B/C rms-norm + weight + bias +
// rotary, x/z MIMO scaling, softplus/exp/sigmoid discretization), then updates
// the state and, when producing outputs, applies the D skip, the SiLU(z) gate
// and the MIMO output combine. Warps own state rows p, lanes stride d, so the
// state update and the q.S contraction share registers and need no sync.
//
// short ubatches (decode): one kernel, serial over the tokens of the sequence.
// long ubatches (prefill): the recurrence is affine in S, so with chunks of
// M3_CHUNK tokens S_end(n) = P_n S_end(n-1) + L_n, where P_n is the product of
// the chunk's alphas and L_n the chunk-local state run from S = 0:
//   angles:  per (head, seq): serial phase cumsum -> per-token angle buffer
//   phase 1: per (chunk, head, seq): L_n and P_n                (parallel)
//   phase 2: per (head, seq): S_end scan, leaves chunk carry-ins (serial over chunks)
//   phase 3: per (chunk, head, seq): outputs from the carry-in  (parallel)

#define M3_CHUNK    32
#define M3_MAX_R    8
#define M3_NTHREADS 256

struct m3_params {
    const float * norm_precomputed = nullptr;
    int norm_mode = 0;
    const float * rms_precomputed = nullptr;
    const float * coefs_precomputed = nullptr;
    const float * pdyn;   int64_t pdyn_s;   // token stride (floats)
    const float * pstat;  int64_t pstat_s;
    const float * bias;                     // (D_qk, 2R, H)
    const float * mxz;                      // (D_v, 2R, H)
    const float * mimo_o;                   // (D_v, R, H)
    const float * norms;                    // (D_qk, 2)
    const float * misc;                     // (H, 2)
    const float * s_in;   int64_t s_in_s;   // seq stride (floats)
    float       * y;                        // (D_v, H, n_tok)
    float       * s_out;                    // (n_embd_s, n_seqs), contiguous
    float       * ang;                      // (n_ang, H, n_tok) per-token angles (chunked path)
    float       * wstate;                   // (n_chunks, H, n_seqs) x SD (chunked path)
    float       * wdecay;                   // (n_chunks, H, n_seqs)
    int D_qk, R, D_v, H, n_ang;
    int T, n_seqs, n_chunks;
    int64_t n_embd_s, off_K, off_V, off_A;
    float eps, a_floor;
};

enum m3_mode { M3_SERIAL, M3_PHASE1, M3_PHASE3 };

static __device__ __forceinline__ float m3_softplus(float x) {
    return fmaxf(x, 0.0f) + logf(expf(-fabsf(x)) + 1.0f);
}

struct m3_coefs { float dt, alpha, beta, gamma; };

static __device__ __forceinline__ m3_coefs m3_token_coefs(const m3_params & P, int h, int64_t tok) {
    const float * ps = P.pstat + tok*P.pstat_s + (int64_t) h*(2*P.D_v + 3);
    m3_coefs c;
    c.dt    = m3_softplus(ps[2*P.D_v + 0] + P.misc[h]);
    const float a    = fminf(-m3_softplus(ps[2*P.D_v + 1]), -P.a_floor);
    c.alpha = expf(a*c.dt);
    const float trap = 1.0f/(1.0f + expf(-ps[2*P.D_v + 2]));
    c.beta  = (1.0f - trap)*c.dt*c.alpha;
    c.gamma = trap*c.dt;
    return c;
}

#if defined(GGML_USE_HIP) && defined(OLALA_M3_WAVE_COEFS)

static __device__ __forceinline__
m3_coefs m3_token_coefs_wave(
    const m3_params & P,
    int h,
    int64_t tok
) {
    m3_coefs cf = {};

    const int wave_size = warpSize;
    const int lane = threadIdx.x % wave_size;

    if (lane == 0) {
        cf = m3_token_coefs(P, h, tok);
    }

    cf.dt    = __shfl(cf.dt,    0, wave_size);
    cf.alpha = __shfl(cf.alpha, 0, wave_size);
    cf.beta  = __shfl(cf.beta,  0, wave_size);
    cf.gamma = __shfl(cf.gamma, 0, wave_size);

    return cf;
}

#endif


static __device__ __forceinline__ float m3_wrap(float a) {
    return a - 6.283185307179586f*rintf(a*0.15915494309189535f);
}

// builds k (and q, z if wanted) for token `tok` into shared memory from the raw
// projections; cs/sn must hold the token's rotary cos/sin, rms the 2R scales.
// v always. Caller syncs before and after.
template<bool PRE_GATE = false,
         int VSTRIDE = 0, int VSW = 0, int ROTARY_MODE = 0,
          int STATIC_BLOCK = 0,
          int STATIC_QZ = -1,
          bool STATIC_DIMS = (STATIC_BLOCK > 0),
          int NORM_MODE = 0, bool WEIGHT_V = false,
          bool ROT_FMA = false, int PREP_GROUPS = 1, bool OUTPUT_WEIGHT = false>
static __device__ __forceinline__ void m3_build_operands(
        const m3_params & P, int h, int64_t tok, const float * cs, const float * sn, const float * rms,
        float * k, float * q, float * v, float * z, bool want_qz_runtime, float v_weight = 1.0f) {
    static_assert(!OUTPUT_WEIGHT || PRE_GATE);

    static_assert(
        STATIC_QZ >= -1 && STATIC_QZ <= 1
    );

    static_assert(
        PREP_GROUPS == 1 ||
        PREP_GROUPS == 2 ||
        PREP_GROUPS == 4);

    const int nth = (STATIC_BLOCK > 0
        ? STATIC_BLOCK : blockDim.x)/PREP_GROUPS;

    const int tid = PREP_GROUPS == 1
        ? threadIdx.x : threadIdx.x % nth;

    const bool want_qz = STATIC_QZ >= 0
        ? (STATIC_QZ != 0) : want_qz_runtime;
    const int D_qk = STATIC_DIMS
        ? 128 : P.D_qk;

    const int R = STATIC_DIMS
        ? 4 : P.R;

    const int D_v = STATIC_DIMS
        ? 64 : P.D_v;
    const float * pd     = P.pdyn + tok*P.pdyn_s;
    const float * bias_h = P.bias + (int64_t) h*2*R*D_qk;
    const int     half   = D_qk/2, quarter = D_qk/4;


    static_assert(
        ROTARY_MODE >= 0 && ROTARY_MODE <= 2
    );

    if constexpr (ROTARY_MODE == 0) {

const int n_kq = (want_qz ? 2 : 1)*R*D_qk;
    for (int j = tid; j < n_kq; j += nth) {
        const int g = j / D_qk;
        const int d = j % D_qk;
        const float * src = pd + g*D_qk;
        const float * w   = P.norms + (g < R ? 0 : D_qk);
        const float * b   = bias_h + g*D_qk;
        const float   sc  = rms[g];
        float out;
        if (d < quarter) {
            const float v0 = src[d]*sc*w[d] + b[d];
            const float v2 = src[d + half]*sc*w[d + half] + b[d + half];
            out = v0*cs[d] - v2*sn[d];
        } else if (d >= half && d < half + quarter) {
            const int i = d - half;
            const float v0 = src[i]*sc*w[i] + b[i];
            const float v2 = src[d]*sc*w[d] + b[d];
            out = v0*sn[i] + v2*cs[i];
        } else {
            out = src[d]*sc*w[d] + b[d];
        }
        if (g < R) {
            k[j] = out;
        } else {
            q[j - R*D_qk] = out;
        }
    }

    } else {

        // Optimized path is dispatched only for
        // Q128 / V64 / R4.
        constexpr int Q = 128;
        constexpr int HALF = Q / 2;
        constexpr int QUARTER = Q / 4;

        const int groups =
            (want_qz ? 2 : 1)*R;

        if constexpr (ROTARY_MODE == 1) {

            // First loop: each thread owns
            // both elements of one rotary pair.

            for (int j = tid;
                 j < groups*QUARTER;
                 j += nth) {

                const int g = j / QUARTER;
                const int d = j % QUARTER;

                const float * src =
                    NORM_MODE == 0
                    ? pd + g*Q
                    : P.norm_precomputed
                      + tok*(2*R*Q) + g*Q;

                const float * w =
                    P.norms + (g < R ? 0 : Q);

                const float * b =
                    bias_h + g*Q;

                float * dst = g < R
                    ? k + g*Q
                    : q + (g-R)*Q;

                const float sc = rms[g];

                const float v0 =
                    (NORM_MODE == 0 ? (src[d]*sc*w[d] + b[d])
                    : NORM_MODE == 1 ? (src[d]*w[d] + b[d])
                    : (src[d] + b[d]));

                const float v2 =
                    (NORM_MODE == 0 ? (src[d + HALF]*sc*w[d + HALF]
                    + b[d + HALF])
                    : NORM_MODE == 1 ? (src[d + HALF]*w[d + HALF] + b[d + HALF])
                    : (src[d + HALF] + b[d + HALF]));

                // P12.2.11:
                // Preserve A0 rotary rounding
                // when grouped angles are enabled.
                if constexpr (ROT_FMA) {
                    dst[d] = fmaf(
                        v0, cs[d], -(v2*sn[d]));

                    dst[d + HALF] = fmaf(
                        v0, sn[d], v2*cs[d]);
                } else {
                    dst[d] =
                        v0*cs[d] - v2*sn[d];

                    dst[d + HALF] =
                        v0*sn[d] + v2*cs[d];
                }
            }

            // Second loop: non-rotary dimensions.
            // Maps 0..63 to 32..63 and 96..127.

            for (int j = tid;
                 j < groups*HALF;
                 j += nth) {

                const int g = j / HALF;
                const int u = j % HALF;

                const int d = u < QUARTER
                    ? u + QUARTER
                    : u + HALF;

                const float * src =
                    NORM_MODE == 0
                    ? pd + g*Q
                    : P.norm_precomputed
                      + tok*(2*R*Q) + g*Q;

                const float * w =
                    P.norms + (g < R ? 0 : Q);

                const float * b =
                    bias_h + g*Q;

                float * dst = g < R
                    ? k + g*Q
                    : q + (g-R)*Q;

                const float sc = rms[g];

                dst[d] =
                    (NORM_MODE == 0 ? (src[d]*sc*w[d] + b[d])
                    : NORM_MODE == 1 ? (src[d]*w[d] + b[d])
                    : (src[d] + b[d]));
            }

        } else {

            // Mode 2: 96 tasks per group.
            // 32 rotary pairs + 64 plain elements.

            constexpr int TASKS =
                QUARTER + HALF;

            for (int j = tid;
                 j < groups*TASKS;
                 j += nth) {

                const int g = j / TASKS;
                const int u = j % TASKS;

                const float * src =
                    pd + g*Q;

                const float * w =
                    P.norms + (g < R ? 0 : Q);

                const float * b =
                    bias_h + g*Q;

                float * dst = g < R
                    ? k + g*Q
                    : q + (g-R)*Q;

                const float sc = rms[g];

                if (u < QUARTER) {

                    const int d = u;

                    const float v0 =
                        src[d]*sc*w[d] + b[d];

                    const float v2 =
                        src[d + HALF]*sc*w[d + HALF]
                        + b[d + HALF];

                    dst[d] =
                        v0*cs[d] - v2*sn[d];

                    dst[d + HALF] =
                        v0*sn[d] + v2*cs[d];

                } else {

                    const int d = u < HALF
                        ? u
                        : u + QUARTER;

                    dst[d] =
                        src[d]*sc*w[d] + b[d];
                }
            }
        }
    }


    const float * ps   = P.pstat + tok*P.pstat_s + (int64_t) h*(2*D_v + 3);
    const float * mx_h = P.mxz + (int64_t) h*2*R*D_v;
    for (int j = tid; j < R*D_v; j += nth) {
        const int p = j % D_v;
        const int vs = VSTRIDE > 0
            ? VSTRIDE : D_v;
        const int rank = j / D_v;
        const int vi = rank*vs + (p ^ (rank*VSW));
        if constexpr (WEIGHT_V) {
            const float v_raw =
                ps[D_v + p]*mx_h[j];

            v[vi] = v_raw*v_weight;
        } else {
            v[vi] = ps[D_v + p]*mx_h[j];
        }
        if (want_qz) {
            const float zv = ps[p]*mx_h[R*D_v + j];

            if constexpr (PRE_GATE) {
                if constexpr (OUTPUT_WEIGHT) {

                    const float gate =
                        zv/(1.0f + expf(-zv));

                    const float * mo =
                        P.mimo_o + (int64_t) h*R*D_v;

                    z[vi] = mo[j]*gate;

                } else {

                    z[vi] = zv/(1.0f + expf(-zv));
                }
            } else {
                z[vi] = zv;
            }
        }
    }
}

// rms scales of the 2R groups of B/C of token `tok` (one warp per group)
static __device__ __forceinline__ void m3_rms(const m3_params & P, int64_t tok, float * rms, int n_groups) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE, nw = blockDim.x / WARP_SIZE;
    const float * pd = P.pdyn + tok*P.pdyn_s;
    for (int g = warp; g < n_groups; g += nw) {
        float s = 0.0f;
        for (int d = lane; d < P.D_qk; d += WARP_SIZE) {
            const float x = pd[g*P.D_qk + d];
            s += x*x;
        }
        s = warp_reduce_sum(s);
        if (lane == 0) {
            rms[g] = rsqrtf(s/P.D_qk + P.eps);
        }
    }
}

#if defined(GGML_USE_HIP)

// P9.3.1: RMS depends on token and rank,
// but not on the Mamba head.
static __global__ void mamba3_mimo_rms_hip(
        const m3_params P,
        float * rms_out) {

    const int64_t tok = blockIdx.x;

    m3_rms(
        P,
        tok,
        rms_out + tok*2*P.R,
        2*P.R
    );
}

// P9.3.6: RMS and head-independent angle factors.
static __global__ void
mamba3_mimo_rms_tanh_hip(
        const m3_params P,
        float * rms_out,
        float * tanh_out) {

    const int64_t tok = blockIdx.x;

    m3_rms(
        P,
        tok,
        rms_out + tok*2*P.R,
        2*P.R
    );

    const float * src =
        P.pdyn + tok*P.pdyn_s +
        2*P.R*P.D_qk;

    float * dst =
        tanh_out + tok*P.n_ang;

    for (int i = threadIdx.x;
         i < P.n_ang;
         i += blockDim.x) {

        dst[i] =
            tanhf(src[i])*3.14159265358979f;
    }
}






// P10.9.3: retain the original projections in VGPR.
// One physical wave32 owns one complete RMS group.
// Dispatched only on validated wave32 configurations.

template<int NORM_MODE>
static __global__ void
mamba3_mimo_rms_tanh_normalize_vgpr_hip(
        const m3_params P,
        float * rms_out,
        float * tanh_out,
        float * norm_out) {

    static_assert(NORM_MODE == 1 ||
                  NORM_MODE == 2);

    constexpr int Q = 128;
    constexpr int R = 4;
    constexpr int WS = 32;
    constexpr int ITEMS = 2*R*Q;
    constexpr int PER_LANE = Q/WS;

    const int tid = threadIdx.x;
    const int lane = tid % WS;
    const int g = tid / WS;

    const int64_t tok = blockIdx.x;

    const float * pd =
        P.pdyn + tok*P.pdyn_s;

    const float * src = pd + g*Q;

    float values[PER_LANE];
    float sum = 0.0f;

    // Preserve the original lane-local RMS order.

    #pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {

        const int d = lane + i*WS;

        const float x = src[d];

        values[i] = x;

        sum = fmaf(x, x, sum);
    }

    // Same physical-wave reduction as m3_rms.

    sum = warp_reduce_sum(sum);

    float sc = 0.0f;

    if (lane == 0) {

        sc = rsqrtf(sum/P.D_qk + P.eps);

        rms_out[tok*2*R + g] = sc;
    }

    // Broadcast only within the owning wave.
    sc = __shfl(sc, 0, WS);

    const float * w =
        P.norms + (g < R ? 0 : Q);

    float * dst =
        norm_out + tok*ITEMS + g*Q;

    #pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {

        const int d = lane + i*WS;

        const float v = values[i]*sc;

        if constexpr (NORM_MODE == 1) {

            dst[d] = v;

        } else {

            dst[d] = v*w[d];
        }
    }

    // Original head-independent angular factors.

    for (int i = tid;
         i < P.n_ang;
         i += blockDim.x) {

        tanh_out[tok*P.n_ang + i] =
            tanhf(pd[ITEMS + i])
            *3.14159265358979f;
    }
}

// P10.9.2: fused RMS, tanh and normalization.
template<int NORM_MODE>
static __global__ void
mamba3_mimo_rms_tanh_normalize_hip(
        const m3_params P,
        float * rms_out,
        float * tanh_out,
        float * norm_out) {

    static_assert(NORM_MODE == 1 || NORM_MODE == 2);

    constexpr int Q = 128;
    constexpr int R = 4;
    constexpr int ITEMS = 2*R*Q;

    __shared__ float rms_local[2*R];

    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;

    const float * pd =
        P.pdyn + tok*P.pdyn_s;

    // Preserve original RMS arithmetic.
    m3_rms(P, tok, rms_local, 2*R);

    // Every thread must see all RMS values.
    __syncthreads();

    if (tid < 2*R) {
        rms_out[tok*2*R + tid] =
            rms_local[tid];
    }

    // Preserve original tanh arithmetic.
    for (int i = tid;
         i < P.n_ang;
         i += blockDim.x) {

        tanh_out[tok*P.n_ang + i] =
            tanhf(pd[ITEMS + i])
            *3.14159265358979f;
    }

    float * dst = norm_out + tok*ITEMS;

    // Same normalization as P10.9.1.
    for (int j = tid;
         j < ITEMS;
         j += blockDim.x) {

        const int g = j / Q;
        const int d = j % Q;

        const float v =
            pd[j]*rms_local[g];

        if constexpr (NORM_MODE == 1) {

            dst[j] = v;

        } else {

            const float * w =
                P.norms + (g < R ? 0 : Q);

            dst[j] = v*w[d];
        }
    }
}

// P10.9.1: head-independent FP32 normalization.
template<int NORM_MODE>
static __global__ void mamba3_mimo_normalize_hip(
        const m3_params P,
        const float * rms_in,
        float * norm_out) {

    static_assert(NORM_MODE == 1 || NORM_MODE == 2);

    constexpr int Q = 128;
    constexpr int R = 4;
    constexpr int ITEMS = 2*R*Q;

    const int64_t tok = blockIdx.x;

    const float * pd =
        P.pdyn + tok*P.pdyn_s;

    const float * rms =
        rms_in + tok*2*R;

    float * dst =
        norm_out + tok*ITEMS;

    for (int j = threadIdx.x;
         j < ITEMS;
         j += blockDim.x) {

        const int g = j / Q;
        const int d = j % Q;

        const float v = pd[j]*rms[g];

        if constexpr (NORM_MODE == 1) {

            dst[j] = v;

        } else {

            const float * w =
                P.norms + (g < R ? 0 : Q);

            dst[j] = v*w[d];
        }
    }
}

// Copy precomputed RMS into the existing LDS layout.
// The caller retains the original preparation barrier.
template<bool PRE_RMS>
static __device__ __forceinline__
void m3_rms_prefill(
        const m3_params & P,
        int64_t tok,
        float * rms,
        int n_groups) {

    if constexpr (PRE_RMS) {

        const float * src =
            P.rms_precomputed + tok*2*P.R;

        for (int g = threadIdx.x;
             g < n_groups;
             g += blockDim.x) {

            rms[g] = src[g];
        }

    } else {
        m3_rms(P, tok, rms, n_groups);
    }
}

#endif // GGML_USE_HIP



template <m3_mode mode, bool state_in_smem, int RT>
static __global__ void __launch_bounds__(M3_NTHREADS) mamba3_mimo_scan_cuda(const m3_params P) {
    const int h   = blockIdx.y;
    const int seq = blockIdx.z;
    const int nc  = blockIdx.x;

    const int tid = threadIdx.x, nth = blockDim.x;
    const int lane = tid % WARP_SIZE, warp = tid / WARP_SIZE, nw = nth / WARP_SIZE;

    constexpr int R = RT;
    const int D_qk = P.D_qk, D_v = P.D_v, H = P.H, n_ang = P.n_ang;
    const int64_t SD = (int64_t) D_qk*D_v;

    const int t0 = mode == M3_SERIAL ? 0   : nc*M3_CHUNK;
    const int tc = mode == M3_SERIAL ? P.T : min(M3_CHUNK, P.T - t0);
    const int64_t tok0 = (int64_t) seq*P.T;

    const float * s_in  = P.s_in  + seq*P.s_in_s;
    float       * s_out = P.s_out + seq*P.n_embd_s;
    float       * W     = mode == M3_SERIAL ? nullptr : P.wstate + (((int64_t) seq*H + h)*P.n_chunks + nc)*SD;

    // shared: [ k x2 | q | v x2 | z | cs | sn | ang | rms | (S) ]
    extern __shared__ float smem[];
    float * kb  = smem;
    float * qb  = kb  + 2*R*D_qk;
    float * vb  = qb  + R*D_qk;
    float * zb  = vb  + 2*R*D_v;
    float * cs  = zb  + R*D_v;
    float * sn  = cs  + n_ang;
    float * ang = sn  + n_ang;
    float * rms = ang + n_ang;
    float * S   = state_in_smem ? rms + 2*R : (mode == M3_SERIAL ? s_out + h*SD : W);

    // initial state
    for (int64_t i = tid; i < SD; i += nth) {
        float s0;
        if constexpr (mode == M3_SERIAL) {
            s0 = s_in[h*SD + i];
        } else if constexpr (mode == M3_PHASE1) {
            s0 = 0.0f;
        } else {
            s0 = W[i]; // carry-in left by phase 2
        }
        if (state_in_smem || mode != M3_PHASE3) {
            S[i] = s0;
        }
    }
    if constexpr (mode == M3_SERIAL) {
        for (int i = tid; i < n_ang; i += nth) {
            ang[i] = s_in[P.off_A + h*n_ang + i];
        }
    }

    // previous token's k/v: from the cache at the sequence start, else rebuilt
    int prv = 1;
    if (t0 == 0) {
        for (int j = tid; j < R*D_qk; j += nth) {
            kb[prv*R*D_qk + j] = s_in[P.off_K + (int64_t) h*R*D_qk + j];
        }
        for (int j = tid; j < R*D_v; j += nth) {
            vb[prv*R*D_v + j] = s_in[P.off_V + (int64_t) h*R*D_v + j];
        }
    } else {
        const int64_t ptok = tok0 + t0 - 1;
        for (int i = tid; i < n_ang; i += nth) {
            float s, c;
            sincosf(P.ang[(ptok*H + h)*n_ang + i], &s, &c);
            cs[i] = c; sn[i] = s;
        }
        m3_rms(P, ptok, rms, R);
        __syncthreads();
        m3_build_operands(P, h, ptok, cs, sn, rms, kb + prv*R*D_qk, qb, vb + prv*R*D_v, zb, false);
    }
    __syncthreads();

    float pa = 1.0f; // running alpha product (phase 1)
    const float D_h = P.misc[H + h];
    const float * mo_h = P.mimo_o + (int64_t) h*R*D_v;

    for (int t = 0; t < tc; ++t) {
        const int64_t tok = tok0 + t0 + t;
        const int cur = prv ^ 1;
        constexpr bool want_y = mode != M3_PHASE1;

        #if defined(GGML_USE_HIP) && defined(OLALA_M3_WAVE_COEFS)
        const m3_coefs cf = [&]() {
            if constexpr (mode == M3_SERIAL) {
                return m3_token_coefs(P, h, tok);
            } else {
                return m3_token_coefs_wave(P, h, tok);
            }
        }();
#else
        const m3_coefs cf = m3_token_coefs(P, h, tok);
#endif
        if constexpr (mode == M3_PHASE1) {
            pa *= cf.alpha;
        }

        for (int i = tid; i < n_ang; i += nth) {
            float a;
            if constexpr (mode == M3_SERIAL) {
                a = m3_wrap(ang[i] + tanhf(P.pdyn[tok*P.pdyn_s + 2*R*D_qk + i])*3.14159265358979f*cf.dt);
                ang[i] = a;
            } else {
                a = P.ang[(tok*H + h)*n_ang + i];
            }
            float s, c;
            sincosf(a, &s, &c);
            cs[i] = c; sn[i] = s;
        }
        m3_rms(P, tok, rms, want_y ? 2*R : R);
        __syncthreads();

        float * k_c = kb + cur*R*D_qk;
        float * v_c = vb + cur*R*D_v;
        const float * k_p = kb + prv*R*D_qk;
        const float * v_p = vb + prv*R*D_v;
        m3_build_operands(P, h, tok, cs, sn, rms, k_c, qb, v_c, zb, want_y);
        __syncthreads();

        for (int p = warp; p < D_v; p += nw) {
            float vc[R], vp[R], acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                vc[r]  = v_c[r*D_v + p];
                vp[r]  = v_p[r*D_v + p];
                acc[r] = 0.0f;
            }
            float * Sp = S + (int64_t) p*D_qk;
            for (int d = lane; d < D_qk; d += WARP_SIZE) {
                float c_acc = 0.0f, p_acc = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    c_acc += vc[r]*k_c[r*D_qk + d];
                    p_acc += vp[r]*k_p[r*D_qk + d];
                }
                const float s = cf.alpha*Sp[d] + cf.beta*p_acc + cf.gamma*c_acc;
                Sp[d] = s;
                if constexpr (want_y) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r] += s*qb[r*D_qk + d];
                    }
                }
            }
            if constexpr (want_y) {
                float yp = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float o  = warp_reduce_sum(acc[r]) + D_h*vc[r];
                    const float zv = zb[r*D_v + p];
                    yp += mo_h[r*D_v + p]*o*(zv/(1.0f + expf(-zv)));
                }
                if (lane == 0) {
                    P.y[(tok*H + h)*D_v + p] = yp;
                }
            }
        }
        __syncthreads();
        prv = cur;
    }

    const bool last = mode == M3_SERIAL || (mode == M3_PHASE3 && nc == P.n_chunks - 1);
    if (last) {
        // k/v of the last token feed the next ubatch's trapezoid term
        for (int j = tid; j < R*D_qk; j += nth) {
            s_out[P.off_K + (int64_t) h*R*D_qk + j] = kb[prv*R*D_qk + j];
        }
        for (int j = tid; j < R*D_v; j += nth) {
            s_out[P.off_V + (int64_t) h*R*D_v + j] = vb[prv*R*D_v + j];
        }
    }
    if constexpr (mode == M3_SERIAL) {
        for (int i = tid; i < n_ang; i += nth) {
            s_out[P.off_A + h*n_ang + i] = ang[i];
        }
        if constexpr (state_in_smem) {
            for (int64_t i = tid; i < SD; i += nth) {
                s_out[h*SD + i] = S[i];
            }
        }
    }
    if constexpr (mode == M3_PHASE1) {
        if constexpr (state_in_smem) {
            for (int64_t i = tid; i < SD; i += nth) {
                W[i] = S[i];
            }
        }
        if (tid == 0) {
            P.wdecay[((int64_t) seq*H + h)*P.n_chunks + nc] = pa;
        }
    }
}

#if defined(GGML_USE_HIP)

template<m3_mode mode, int BLOCK, int SPLIT,
         int WS, int GROUP = WS, bool PRE_GATE = false, int PAD = 0, int VSW = 0, int REG_MASK = 0, bool RELAX_SYNC = false, bool PRE_RMS = false, bool PRE_COEFS = false, int ROTARY_MODE = 0, bool PREV_PRODUCT = false, int STATIC_MASK = 0, int REDUCE_MODE = 0, int NORM_MODE = 0, int ANGLE_BATCH = 0, int OPERAND_BATCH = 0, bool COMPACT_LDS = false, int PREP_GROUPS = 1, bool OUTPUT_WEIGHT = false>
static __global__ void __launch_bounds__(BLOCK)
mamba3_mimo_prefill_vgpr(const m3_params P) {
    static_assert(NORM_MODE >= 0 && NORM_MODE <= 2);
    static_assert(NORM_MODE == 0 || ROTARY_MODE == 1);
    static_assert(NORM_MODE == 0 || PRE_RMS);

    static_assert(REDUCE_MODE >= 0 && REDUCE_MODE <= 3);
    static_assert(STATIC_MASK >= 0 && STATIC_MASK <= 7);
    static_assert(REG_MASK >= 0 && REG_MASK <= 15);
    static_assert(!(REG_MASK & 8) || !(REG_MASK & 1));


    static_assert(mode == M3_PHASE1 ||
                  mode == M3_PHASE3);

    static_assert(WS == 32 || WS == 64);

    constexpr int RT = 4;
    constexpr int Q = 128;
    constexpr int V = 64;
    constexpr int VS = V + PAD;

    static_assert(VSW == 0 ||
                  VSW == 4 ||
                  VSW == 8 ||
                  VSW == 16);

    static_assert(PAD == 0 ||
                  PAD == 1 ||
                  PAD == 16);
    constexpr int ROWS = V / SPLIT;
    static_assert(GROUP == 8 || GROUP == 16 ||
                  GROUP == 32 || GROUP == 64);

    static_assert(GROUP <= WS);
    static_assert(WS % GROUP == 0);

    constexpr int NW = BLOCK / GROUP;
    constexpr int ROW_ITEMS = ROWS / NW;
    constexpr int COL_ITEMS = Q / GROUP;

    static_assert(ROWS % NW == 0);
    static_assert(Q % GROUP == 0);

    // Every thread owns these state elements
    // for the entire recurrent token loop.
    float state_reg[ROW_ITEMS][COL_ITEMS];

    const int h   = blockIdx.y;
    const int seq = blockIdx.z;
    const int nc = blockIdx.x / SPLIT;
    const int part = blockIdx.x % SPLIT;
    const int p_begin = part * ROWS;

    const int tid = threadIdx.x;
    constexpr int nth = BLOCK;
    const int lane = tid % GROUP;
    const int warp = tid / GROUP;
    const int nw = nth / GROUP;

    constexpr int R = RT;
    const int D_qk = P.D_qk, D_v = P.D_v, H = P.H, n_ang = P.n_ang;
    const int64_t SD = (int64_t) D_qk*D_v;

    const int t0 = mode == M3_SERIAL ? 0   : nc*M3_CHUNK;
    const int tc = mode == M3_SERIAL ? P.T : min(M3_CHUNK, P.T - t0);
    const int64_t tok0 = (int64_t) seq*P.T;

    const float * s_in  = P.s_in  + seq*P.s_in_s;
    float       * s_out = P.s_out + seq*P.n_embd_s;
    float       * W     = mode == M3_SERIAL ? nullptr : P.wstate + (((int64_t) seq*H + h)*P.n_chunks + nc)*SD;

    // shared: [ k x2 | q | v x2 | z | cs | sn | ang | rms | (S) ]
    extern __shared__ float smem[];
    float * kb  = smem;
    float * qb  = kb  + 2*R*D_qk;
    float * vb  = qb  + R*D_qk;
    float * zb  = vb + 2*R*VS;
    float * cs  = zb + R*VS;
    float * sn  = cs  + n_ang;
    float * ang = sn  + n_ang;
    float * rms = ang + n_ang;

    static_assert(
        ANGLE_BATCH == 0 ||
        ANGLE_BATCH == 2 ||
        ANGLE_BATCH == 4 ||
        ANGLE_BATCH == 8 ||
        ANGLE_BATCH == 16 ||
        ANGLE_BATCH == 32);

    static_assert(
        ANGLE_BATCH == 0 ||
        mode == M3_PHASE3);

    constexpr int ANGLE_STORAGE =
        ANGLE_BATCH > 0
            ? ANGLE_BATCH*32 : 1;

    __shared__ float batch_cs[ANGLE_STORAGE];
    __shared__ float batch_sn[ANGLE_STORAGE];

    // P12.3.1b: grouped recurrent operands.

    static_assert(
        OPERAND_BATCH == 0 ||
        OPERAND_BATCH == 2 ||
        OPERAND_BATCH == 4);

    static_assert(
        OPERAND_BATCH == 0 ||
        (mode == M3_PHASE3 &&
         ANGLE_BATCH == 32 &&
         NORM_MODE == 1 &&
         PREV_PRODUCT &&
         RELAX_SYNC &&
         !(REG_MASK & 1)));


    // P12.5.1: parallel grouped operand preparation.

    static_assert(
        PREP_GROUPS == 1 ||
        PREP_GROUPS == 2 ||
        PREP_GROUPS == 4);

    static_assert(
        PREP_GROUPS == 1 ||
        (COMPACT_LDS &&
         OPERAND_BATCH == 4 &&
         BLOCK % PREP_GROUPS == 0));


    // P12.6.3: prepare weighted output gates.

    static_assert(
        !OUTPUT_WEIGHT ||
        (mode == M3_PHASE3 &&
         PRE_GATE &&
         REDUCE_MODE == 3 &&
         OPERAND_BATCH == 4 &&
         COMPACT_LDS &&
         PREP_GROUPS == 4));

    constexpr int BK = R*Q;
    constexpr int BV = R*VS;

    constexpr int OK_STORAGE =
        OPERAND_BATCH > 0 ? OPERAND_BATCH*BK : 1;

    constexpr int OV_STORAGE =
        OPERAND_BATCH > 0 ? OPERAND_BATCH*BV : 1;

    // P12.4.1: reuse dynamic LDS after initialization.
    static_assert(
        !COMPACT_LDS || OPERAND_BATCH > 0);

    static_assert(
        !COMPACT_LDS ||
        (PREV_PRODUCT && RELAX_SYNC &&
         NORM_MODE == 1));

    __shared__ float static_grouped_k[
        COMPACT_LDS ? 1 : OK_STORAGE];

    __shared__ float static_grouped_q[
        COMPACT_LDS ? 1 : OK_STORAGE];

    __shared__ float static_grouped_v[
        COMPACT_LDS ? 1 : OV_STORAGE];

    __shared__ float static_grouped_z[
        COMPACT_LDS ? 1 : OV_STORAGE];

    float * grouped_k = COMPACT_LDS
        ? smem : static_grouped_k;

    float * grouped_q = COMPACT_LDS
        ? smem + OK_STORAGE : static_grouped_q;

    float * grouped_v = COMPACT_LDS
        ? smem + 2*OK_STORAGE : static_grouped_v;

    float * grouped_z = COMPACT_LDS
        ? smem + 2*OK_STORAGE + OV_STORAGE
        : static_grouped_z;






    // Initialize the recurrent state in registers.
    #pragma unroll
    for (int ri = 0; ri < ROW_ITEMS; ++ri) {
        const int row = p_begin + warp + ri * NW;

        #pragma unroll
        for (int di = 0; di < COL_ITEMS; ++di) {
            const int d = lane + di * GROUP;

            if constexpr (mode == M3_PHASE1) {
                state_reg[ri][di] = 0.0f;
            } else {
                state_reg[ri][di] =
                    W[(int64_t) row * Q + d];
            }
        }
    }

    // previous token's k/v: from the cache at the sequence start, else rebuilt
    int prv = 1;
    if (t0 == 0) {
        for (int j = tid; j < R*D_qk; j += nth) {
            kb[prv*R*D_qk + j] = s_in[P.off_K + (int64_t) h*R*D_qk + j];
        }
        for (int j = tid; j < R*D_v; j += nth) {
            vb[prv*R*VS + (j / D_v)*VS + ((j % D_v) ^ ((j / D_v)*VSW))] = s_in[P.off_V + (int64_t) h*R*D_v + j];
        }
    } else {
        const int64_t ptok = tok0 + t0 - 1;
        for (int i = tid; i < n_ang; i += nth) {
            float s, c;
            sincosf(P.ang[(ptok*H + h)*n_ang + i], &s, &c);
            cs[i] = c; sn[i] = s;
        }
        if constexpr (NORM_MODE == 0) {
            m3_rms_prefill<PRE_RMS>(P, ptok, rms, R);
        }
        __syncthreads();
        m3_build_operands<
            false, VS, VSW, ROTARY_MODE,
            (STATIC_MASK & 1) ? BLOCK : 0,
            (STATIC_MASK & 4) ? 0 : -1,
            (STATIC_MASK & 2) != 0, NORM_MODE,
            false, (ANGLE_BATCH > 0)>(P, h, ptok, cs, sn, rms, kb + prv*R*D_qk, qb, vb + prv*R*VS, zb, false);
    }
    __syncthreads();

    float pa = 1.0f; // running alpha product (phase 1)
    const float D_h = P.misc[H + h];
    const float * mo_h = P.mimo_o + (int64_t) h*R*D_v;


    // P7.2: retain previous K across token iterations.
    // P10.5.1: retain the previous rank-R product.
    float prev_product[ROW_ITEMS][COL_ITEMS];

    if constexpr (PREV_PRODUCT) {

        const float * initial_k =
            kb + prv*R*D_qk;

        const float * initial_v =
            vb + prv*R*VS;

        #pragma unroll
        for (int ri = 0;
             ri < ROW_ITEMS; ++ri) {

            const int p =
                p_begin + warp + ri*NW;

            #pragma unroll
            for (int di = 0;
                 di < COL_ITEMS; ++di) {

                const int d =
                    lane + di*GROUP;

                float product = 0.0f;

                #pragma unroll
                for (int r = 0; r < R; ++r) {

                    product +=
                        initial_v[
                            r*VS + (p ^ (r*VSW))
                        ] *
                        initial_k[r*D_qk + d];
                }

                prev_product[ri][di] = product;
            }
        }
    }

    float kp_persistent[COL_ITEMS][R];

    if constexpr (!PREV_PRODUCT && (REG_MASK & 8)) {

        const float * initial_k =
            kb + prv*R*D_qk;

        #pragma unroll
        for (int di = 0; di < COL_ITEMS; ++di) {

            const int d = lane + di*GROUP;

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                kp_persistent[di][r] =
                    initial_k[r*D_qk + d];
            }
        }
    }

    for (int t = 0; t < tc; ++t) {
        const int64_t tok = tok0 + t0 + t;
        const int cur = prv ^ 1;
        constexpr bool want_y = mode != M3_PHASE1;

        const m3_coefs cf = [&]() {

            if constexpr (PRE_COEFS) {

                static_assert(
                    mode == M3_PHASE1 ||
                    mode == M3_PHASE3
                );

                const float * src =
                    P.coefs_precomputed +
                    (tok*P.H + h)*3;

                return m3_coefs{
                    0.0f,
                    src[0],
                    src[1],
                    src[2]
                };

            } else {

#if defined(GGML_USE_HIP) && defined(OLALA_M3_WAVE_COEFS)
        const m3_coefs cf = [&]() {
            if constexpr (mode == M3_SERIAL) {
                return m3_token_coefs(P, h, tok);
            } else {
                return m3_token_coefs_wave(P, h, tok);
            }
        }();
#else
        const m3_coefs cf = m3_token_coefs(P, h, tok);
#endif

                return cf;
            }

        }();
        if constexpr (mode == M3_PHASE1) {
            pa *= cf.alpha;
        }



        float * k_c;
        float * v_c;

        const float * k_p;
        const float * v_p;

        const float * q_cur = qb;
        const float * z_cur = zb;

        if constexpr (OPERAND_BATCH == 0) {
        if constexpr (ANGLE_BATCH > 0) {

            if (t % ANGLE_BATCH == 0) {

                const int count =
                    min(ANGLE_BATCH, tc-t);

                for (int i = tid;
                     i < count*32;
                     i += nth) {

                    const int at = i/32;
                    const int ai = i%32;

                    const int64_t atok =
                        tok + at;

                    const float angle =
                        P.ang[
                            (atok*H+h)*n_ang+ai
                        ];

                    float sv, cv;

                    sincosf(angle, &sv, &cv);

                    batch_cs[i] = cv;
                    batch_sn[i] = sv;
                }
            }

        } else {
        for (int i = tid; i < n_ang; i += nth) {
            float a;
            if constexpr (mode == M3_SERIAL) {
                a = m3_wrap(ang[i] + tanhf(P.pdyn[tok*P.pdyn_s + 2*R*D_qk + i])*3.14159265358979f*cf.dt);
                ang[i] = a;
            } else {
                a = P.ang[(tok*H + h)*n_ang + i];
            }
            float s, c;
            sincosf(a, &s, &c);
            cs[i] = c; sn[i] = s;
        }
        }
        if constexpr (NORM_MODE == 0) {
            m3_rms_prefill<PRE_RMS>(
                P, tok, rms, want_y ? 2*R : R);
        }
        __syncthreads();

        k_c = kb + cur*R*D_qk;
        v_c = vb + cur*R*VS;
        k_p = kb + prv*R*D_qk;
        v_p = vb + prv*R*VS;
        m3_build_operands<
            PRE_GATE, VS, VSW, ROTARY_MODE,
            (STATIC_MASK & 1) ? BLOCK : 0,
            (STATIC_MASK & 4)
                ? (mode == M3_PHASE1 ? 0 : 1)
                : -1,
            (STATIC_MASK & 2) != 0, NORM_MODE,
            false, (ANGLE_BATCH > 0)>(
            P, h, tok,
            ANGLE_BATCH > 0
                ? batch_cs + (t % (ANGLE_BATCH > 0
                    ? ANGLE_BATCH : 1))*32
                : cs,
            ANGLE_BATCH > 0
                ? batch_sn + (t % (ANGLE_BATCH > 0
                    ? ANGLE_BATCH : 1))*32
                : sn,
            rms,
            k_c, qb, v_c, zb, want_y);
        __syncthreads();



        } else {

            constexpr int B =
                OPERAND_BATCH > 0
                    ? OPERAND_BATCH : 1;

            if (t % B == 0) {

                if (t == 0) {

                    for (int i = tid;
                         i < tc*32; i += nth) {

                        const int at = i/32;
                        const int ai = i%32;

                        const int64_t atok =
                            tok + at;

                        const float angle =
                            P.ang[
                                (atok*H+h)*n_ang+ai
                            ];

                        float sv, cv;

                        sincosf(angle, &sv, &cv);

                        batch_cs[i] = cv;
                        batch_sn[i] = sv;
                    }
                }

                // Publish angles, and protect
                // all previous grouped LDS reads.

                __syncthreads();

                const int count = min(B, tc-t);

                constexpr int PREP_THREADS =
                    BLOCK/PREP_GROUPS;

                const int prep_group =
                    tid/PREP_THREADS;

                for (int j = prep_group;
                     j < count;
                     j += PREP_GROUPS) {

                    const int at = t+j;

                    m3_build_operands<
                        PRE_GATE, VS, VSW, ROTARY_MODE,
                        (STATIC_MASK & 1) ? BLOCK : 0,
                        (STATIC_MASK & 4) ? 1 : -1,
                        (STATIC_MASK & 2) != 0,
                        NORM_MODE, false, true, PREP_GROUPS, OUTPUT_WEIGHT>(
                            P, h, tok+j,
                            batch_cs + at*32,
                            batch_sn + at*32,
                            rms,
                            grouped_k + j*BK,
                            grouped_q + j*BK,
                            grouped_v + j*BV,
                            grouped_z + j*BV,
                            true);
                }

                // Publish all prepared operands.

                __syncthreads();
            }

            const int slot = t % B;

            k_c = grouped_k + slot*BK;
            v_c = grouped_v + slot*BV;

            q_cur = grouped_q + slot*BK;
            z_cur = grouped_z + slot*BV;

            // PREV_PRODUCT supplies the previous
            // rank-R product from registers.

            k_p = k_c;
            v_p = v_c;
        }

        // P7.1: optional register-resident operands.
        // Each thread reuses the same K/Q columns
        // for every recurrent row it owns.

        float kp_reg[COL_ITEMS][R];
        float kc_reg[COL_ITEMS][R];
        float q_reg [COL_ITEMS][R];

        if constexpr (REG_MASK != 0) {

            #pragma unroll
            for (int di = 0; di < COL_ITEMS; ++di) {

                const int d = lane + di*GROUP;

                #pragma unroll
                for (int r = 0; r < R; ++r) {

                    if constexpr (REG_MASK & 1) {
                        kp_reg[di][r] =
                            k_p[r*D_qk + d];
                    }

                    if constexpr (REG_MASK & 2) {
                        kc_reg[di][r] =
                            k_c[r*D_qk + d];
                    }

                    if constexpr (REG_MASK & 4) {
                        q_reg[di][r] =
                            q_cur[r*D_qk + d];
                    }
                }
            }
        }

        #pragma unroll
        for (int ri = 0; ri < ROW_ITEMS; ++ri) {
            const int p = p_begin + warp + ri * NW;
            float vc[R], vp[R], acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                vc[r]  = v_c[r*VS + (p ^ (r*VSW))];
                vp[r]  = v_p[r*VS + (p ^ (r*VSW))];
                acc[r] = 0.0f;
            }

            #pragma unroll
            for (int di = 0; di < COL_ITEMS; ++di) {
                const int d = lane + di * GROUP;
                float c_acc = 0.0f, p_acc = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    c_acc += vc[r]*((REG_MASK & 2) ? kc_reg[di][r] : k_c[r*D_qk + d]);
                    if constexpr (!PREV_PRODUCT) {
                        p_acc += vp[r]*((REG_MASK & 8) ? kp_persistent[di][r] : ((REG_MASK & 1) ? kp_reg[di][r] : k_p[r*D_qk + d]));
                    }
                }
                if constexpr (PREV_PRODUCT) {

                    p_acc = prev_product[ri][di];

                    prev_product[ri][di] = c_acc;
                }

                const float s = cf.alpha*state_reg[ri][di] + cf.beta*p_acc + cf.gamma*c_acc;
                state_reg[ri][di] = s;
                if constexpr (want_y) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r] += s*((REG_MASK & 4) ? q_reg[di][r] : q_cur[r*D_qk + d]);
                    }
                }
            }
            if constexpr (want_y) {
                float yp = 0.0f;

                if constexpr (REDUCE_MODE == 0) {

                    #pragma unroll
                    for (int r = 0; r < R; ++r) {

                        float sum = acc[r];

                        #pragma unroll
                        for (int off = GROUP / 2;
                             off > 0;
                             off >>= 1) {

                            sum += __shfl_xor(
                                sum, off, GROUP);
                        }

                        const float o = sum + D_h*vc[r];
                    const float zv = z_cur[r*VS + (p ^ (r*VSW))];
                    if constexpr (PRE_GATE) {
                        yp += mo_h[r*D_v + p]*o*zv;
                    } else {
                        yp += mo_h[r*D_v + p]*o*
                            (zv/(1.0f + expf(-zv)));
                    }
                    }

                } else if constexpr (REDUCE_MODE == 1) {

                    static_assert(R == 4);

                    // P10.7.1: two independent reductions
                    // at each shuffle stage.

                    #pragma unroll
                    for (int base = 0;
                         base < R;
                         base += 2) {

                        float sum0 = acc[base];
                        float sum1 = acc[base + 1];

                        #pragma unroll
                        for (int off = GROUP / 2;
                             off > 0;
                             off >>= 1) {

                            sum0 += __shfl_xor(
                                sum0, off, GROUP);

                            sum1 += __shfl_xor(
                                sum1, off, GROUP);
                        }

                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {

                            const int r = base + j;

                            const float sum =
                                j == 0 ? sum0 : sum1;

                            const float o = sum + D_h*vc[r];
                    const float zv = z_cur[r*VS + (p ^ (r*VSW))];
                    if constexpr (PRE_GATE) {
                        yp += mo_h[r*D_v + p]*o*zv;
                    } else {
                        yp += mo_h[r*D_v + p]*o*
                            (zv/(1.0f + expf(-zv)));
                    }
                        }
                    }

                } else if constexpr (REDUCE_MODE == 2) {

                    // P10.7.1: four independent reductions
                    // at each shuffle stage.

                    #pragma unroll
                    for (int off = GROUP / 2;
                         off > 0;
                         off >>= 1) {

                        #pragma unroll
                        for (int r = 0; r < R; ++r) {

                            acc[r] += __shfl_xor(
                                acc[r], off, GROUP);
                        }
                    }

                    #pragma unroll
                    for (int r = 0; r < R; ++r) {

                        const float sum = acc[r];

                        const float o = sum + D_h*vc[r];
                    const float zv = z_cur[r*VS + (p ^ (r*VSW))];
                    if constexpr (PRE_GATE) {
                        yp += mo_h[r*D_v + p]*o*zv;
                    } else {
                        yp += mo_h[r*D_v + p]*o*
                            (zv/(1.0f + expf(-zv)));
                    }
                    }
                } else if constexpr (REDUCE_MODE == 3) {

                    // P10.7.3.1:
                    // combine rank contributions locally,
                    // then perform one XOR reduction.
                    //
                    // The recurrent state and all four
                    // local accumulators remain FP32.
                    //
                    // The D skip is added AFTER reduction.

                    static_assert(R == 4);
                    static_assert(mode == M3_PHASE3);

                    float weighted = 0.0f;
                    float direct = 0.0f;

                    #pragma unroll
                    for (int r = 0; r < R; ++r) {

                        const float zv =
                            z_cur[r*VS + (p ^ (r*VSW))];

                        float gate;

                        if constexpr (PRE_GATE) {
                            gate = zv;
                        } else {
                            gate =
                                zv/(1.0f + expf(-zv));
                        }

                        const float w =
                            OUTPUT_WEIGHT
                                ? gate
                                : mo_h[r*D_v + p]*gate;

                        weighted += w*acc[r];

                        direct += w*(D_h*vc[r]);
                    }

                    #pragma unroll
                    for (int off = GROUP / 2;
                         off > 0;
                         off >>= 1) {

                        weighted += __shfl_xor(
                            weighted, off, GROUP);
                    }

                    yp = weighted + direct;
                }

                if (lane == 0) {
                    P.y[(tok*H + h)*D_v + p] = yp;
                }
            }
        }

        if constexpr (!PREV_PRODUCT && (REG_MASK & 8)) {

            if (t + 1 < tc) {

                #pragma unroll
                for (int di = 0;
                     di < COL_ITEMS; ++di) {

                    const int d = lane + di*GROUP;

                    #pragma unroll
                    for (int r = 0; r < R; ++r) {

                        if constexpr (REG_MASK & 2) {
                            kp_persistent[di][r] =
                                kc_reg[di][r];
                        } else {
                            kp_persistent[di][r] =
                                k_c[r*D_qk + d];
                        }
                    }
                }
            }
        }

        // P9.2: the next token's operand-preparation
        // barrier also protects the previous LDS reads.
        // Final cache writes only read immutable K/V.
        if constexpr (!RELAX_SYNC) {
            __syncthreads();
        }

        prv = cur;
    }

    const bool last = mode == M3_SERIAL || (mode == M3_PHASE3 && nc == P.n_chunks - 1);
    if (last && part == 0) {

        const float * final_k =
            kb + prv*R*D_qk;

        const float * final_v =
            vb + prv*R*VS;

        if constexpr (OPERAND_BATCH > 0) {

            constexpr int B =
                OPERAND_BATCH > 0
                    ? OPERAND_BATCH : 1;

            const int slot = (tc-1) % B;

            final_k = grouped_k + slot*BK;
            final_v = grouped_v + slot*BV;
        }


        // k/v of the last token feed the next ubatch's trapezoid term
        for (int j = tid; j < R*D_qk; j += nth) {
            s_out[P.off_K + (int64_t) h*R*D_qk + j] = final_k[j];
        }
        for (int j = tid; j < R*D_v; j += nth) {
            s_out[P.off_V + (int64_t) h*R*D_v + j] = final_v[(j / D_v)*VS + ((j % D_v) ^ ((j / D_v)*VSW))];
        }
    }

    if constexpr (mode == M3_PHASE1) {

        #pragma unroll
        for (int ri = 0; ri < ROW_ITEMS; ++ri) {

            const int row =
                p_begin + warp + ri * NW;

            #pragma unroll
            for (int di = 0; di < COL_ITEMS; ++di) {

                const int d = lane + di * GROUP;

                W[(int64_t) row * Q + d] =
                    state_reg[ri][di];
            }
        }

        if (tid == 0 && part == 0) {
            P.wdecay[
                ((int64_t) seq * H + h) *
                P.n_chunks + nc
            ] = pa;
        }
    }
}





// P11.3.1: experimental fused phase-1 WMMA.
//
// RDNA4 only. Wave32.
// FP32 state and coefficients.
// No global intermediate K/V matrices.
//
// The local state starts at zero.
// Expand the affine recurrence into a weighted
// contraction of tc+1 rank-4 contributions.
//
// Previous contribution comes from the recurrent
// cache or from the preceding token.
//
// No division by alpha. No fast-math.

using m3_native_half8 =
    _Float16 __attribute__((ext_vector_type(8)));

using m3_native_float8 =
    float __attribute__((ext_vector_type(8)));

template<int BLOCK, bool HILO,
         bool WEIGHT_V = false,
         int ANGLE_GROUP = 0>
static __global__ void __launch_bounds__(BLOCK)
mamba3_mimo_phase1_wmma_hip(
    const m3_params P)
{
#if defined(__gfx1200__) || defined(__gfx1201__)

    constexpr int Q = 128;
    constexpr int V = 64;
    constexpr int R = 4;
    constexpr int BK = 16;

    constexpr int WAVES = BLOCK/32;
    constexpr int TILES = 32/WAVES;

    static_assert(BLOCK == 128 ||
                  BLOCK == 256);

    static_assert(TILES == 8 ||
                  TILES == 4);

    const int tid = threadIdx.x;
    const int wave = tid/32;
    const int lane = tid%32;

    const int lane16 = lane%16;
    const int group = lane/16;

    const int nc = blockIdx.x;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;

    const int t0 = nc*M3_CHUNK;

    const int tc =
        min(M3_CHUNK, P.T-t0);

    const int64_t tok0 =
        (int64_t)seq*P.T + t0;

    const int64_t wi =
        ((int64_t)seq*P.H+h)
        *P.n_chunks+nc;

    const float* s_in =
        P.s_in + seq*P.s_in_s;

    float* W =
        P.wstate + wi*(V*Q);

    // All four rank components of four
    // contributions are held simultaneously.
    //
    // K: [16][128]
    // V: [16][64]

    __shared__ float ks[BK*Q];
    __shared__ float vs[BK*V];

    static_assert(
        ANGLE_GROUP >= 0 &&
        ANGLE_GROUP <= 2);

    static_assert(
        ANGLE_GROUP == 0 || WEIGHT_V);

    constexpr int ANG_SIZE =
        ANGLE_GROUP ? 128 : 32;

    __shared__ float cs[ANG_SIZE];
    __shared__ float sn[ANG_SIZE];

    // Not consumed by NORM_MODE=1.
    __shared__ float rms[2*R];

    __shared__ float weights[M3_CHUNK+1];

    // Compute the original forward decay product.
    // Compute backward contribution weights
    // without dividing by the decay.

    if (tid == 0) {

        float pa = 1.0f;

        for (int t = 0; t < tc; ++t) {

            const float* c =
                P.coefs_precomputed +
                ((tok0+t)*P.H+h)*3;

            pa *= c[0];
        }

        P.wdecay[wi] = pa;

        float suffix = 1.0f;

        // Last current-token contribution.
        const float* last =
            P.coefs_precomputed +
            ((tok0+tc-1)*P.H+h)*3;

        weights[tc] = last[2];

        // Interior U_j coefficients:
        // (alpha_{j+1}*gamma_j + beta_{j+1})
        // times the remaining alpha suffix.

        for (int j = tc-1; j >= 1; --j) {

            const float* c0 =
                P.coefs_precomputed +
                ((tok0+j-1)*P.H+h)*3;

            const float* c1 =
                P.coefs_precomputed +
                ((tok0+j)*P.H+h)*3;

            weights[j] =
                suffix*fmaf(
                    c1[0], c0[2], c1[1]);

            suffix *= c1[0];
        }

        const float* first =
            P.coefs_precomputed +
            (tok0*P.H+h)*3;

        weights[0] =
            suffix*first[1];
    }

    __syncthreads();

    m3_native_float8 acc[TILES];

    #pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {

        acc[tile] = m3_native_float8{};
    }

    // T8: one wave owns a full row of tiles.
    // T4: two waves share the output row.

    const int row0 =
        TILES == 8 ? wave*16
                   : (wave/2)*16;

    const int col0 =
        TILES == 8 ? 0
                   : (wave%2)*64;


    // Each group contains four rank-4 terms.
    // Includes U0, the previous contribution.

    for (int j0 = 0;
         j0 <= tc;
         j0 += 4)
    {
        if constexpr (ANGLE_GROUP != 0) {

            if (tid < 128) {

                const int ag = tid/32;
                const int ai = tid%32;

                const int aj = j0+ag;

                const bool cached =
                    aj == 0 && t0 == 0;

                if (aj <= tc && !cached) {

                    const int64_t atok =
                        tok0+aj-1;

                    float sv, cv;

                    sincosf(
                        P.ang[
                            (atok*P.H+h)
                            *P.n_ang+ai],
                        &sv, &cv);

                    cs[tid] = cv;
                    sn[tid] = sv;
                }
            }

            __syncthreads();
        }

        #pragma unroll
        for (int jg = 0; jg < 4; ++jg) {

            const int j = j0+jg;

            float* kdst =
                ks + jg*R*Q;

            float* vdst =
                vs + jg*R*V;

            if (j > tc) {

                // Zero padding of the final group.

                for (int i = tid;
                     i < R*Q;
                     i += BLOCK) {

                    kdst[i] = 0.0f;
                }

                for (int i = tid;
                     i < R*V;
                     i += BLOCK) {

                    vdst[i] = 0.0f;
                }

            } else if (j == 0 && t0 == 0) {

                // Original sequence boundary.

                for (int i = tid;
                     i < R*Q;
                     i += BLOCK) {

                    kdst[i] =
                        s_in[P.off_K +
                             (int64_t)h*R*Q+i];
                }

                for (int i = tid;
                     i < R*V;
                     i += BLOCK) {

                    const float v_raw =
                        s_in[P.off_V +
                             (int64_t)h*R*V+i];

                    if constexpr (WEIGHT_V) {
                        vdst[i] = v_raw*weights[0];
                    } else {
                        vdst[i] = v_raw;
                    }
                }

            } else {

                const int64_t tok =
                    tok0+j-1;

                if constexpr (ANGLE_GROUP == 0) {

                    if (tid < P.n_ang) {

                        float s, c;

                        sincosf(
                            P.ang[
                                (tok*P.H+h)
                                *P.n_ang+tid],
                            &s, &c);

                        cs[tid] = c;
                        sn[tid] = s;
                    }

                    __syncthreads();
                }

                // Reuse the production C1 operand
                // preparation. K/V only.
                //
                // Q/Z pointers are unused because
                // STATIC_QZ is zero.

                m3_build_operands<
                    false, V, 0, 1,
                    BLOCK, 0, true, 1, WEIGHT_V>(
                        P, h, tok,
                        cs + (ANGLE_GROUP ? jg*32 : 0),
                        sn + (ANGLE_GROUP ? jg*32 : 0),
                        rms,
                        kdst, nullptr,
                        vdst, nullptr,
                        false,
                        WEIGHT_V
                            ? weights[j] : 1.0f);
            }

            // Protect K/V construction and
            // angular reads before reuse.

            if constexpr (ANGLE_GROUP != 2) {
                __syncthreads();
            }

            if constexpr (!WEIGHT_V) {

                if (j <= tc) {

                    const float w = weights[j];

                    for (int i = tid;
                         i < R*V;
                         i += BLOCK) {

                        vdst[i] *= w;
                    }
                }

                __syncthreads();
            }
        }

        if constexpr (ANGLE_GROUP == 2) {
            __syncthreads();
        }

        // All 16 rank contributions now ready.

        m3_native_half8 ah;
        m3_native_half8 al;

        #pragma unroll
        for (int e = 0; e < 8; ++e) {

            const int kk =
                (e/4)*8 + group*4 + e%4;

            const float x =
                vs[kk*V + row0+lane16];

            const _Float16 hi =
                static_cast<_Float16>(x);

            ah[e] = hi;

            if constexpr (HILO) {

                al[e] =
                    static_cast<_Float16>(
                        x -
                        static_cast<float>(hi));
            }
        }

        #pragma unroll
        for (int tile = 0;
             tile < TILES; ++tile) {

            const int col =
                col0 + tile*16 + lane16;

            m3_native_half8 bh;
            m3_native_half8 bl;

            #pragma unroll
            for (int e = 0; e < 8; ++e) {

                const int kk =
                    (e/4)*8 + group*4 + e%4;

                const float x =
                    ks[kk*Q + col];

                const _Float16 hi =
                    static_cast<_Float16>(x);

                bh[e] = hi;

                if constexpr (HILO) {

                    bl[e] =
                        static_cast<_Float16>(
                            x -
                            static_cast<float>(hi));
                }
            }

            acc[tile] =
                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    ah, bh, acc[tile]);

            if constexpr (HILO) {

                acc[tile] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        ah, bl, acc[tile]);

                acc[tile] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        al, bh, acc[tile]);
            }
        }

        // Protect shared operands before
        // preparing the next group.

        __syncthreads();
    }

    // Write the original phase-1 W layout.
    // Phase 2 consumes it without changes.

    #pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {

        const int col =
            col0 + tile*16 + lane16;

        #pragma unroll
        for (int e = 0; e < 8; ++e) {

            const int r =
                row0 + group*8 + e;

            W[r*Q+col] =
                acc[tile][e];
        }
    }

#endif
}

// Runtime guard: no native WMMA kernel may
// execute on an unsupported architecture.


template<int BLOCK, bool HILO>
static void m3_launch_wmma_weight(
    const m3_params & P,
    dim3 grid,
    cudaStream_t stream,
    bool fused)
{
    const char* group_env =
        std::getenv(
            "OLALA_HIP_M3_WMMA_ANGLE_GROUP");

    const int group_mode =
        group_env ? std::atoi(group_env) : 0;

    GGML_ASSERT(group_mode >= 0 &&
                group_mode <= 2);

    GGML_ASSERT(fused || group_mode == 0);

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {

        fprintf(stderr,
            "[M3 PREFILL P11.3.6] "
            "ANGLE_GROUP=%d\n",
            group_mode);
    }

    if (!fused) {

        mamba3_mimo_phase1_wmma_hip<
            BLOCK, HILO, false, 0>
            <<<grid, BLOCK, 0, stream>>>(P);

    } else if (group_mode == 2) {

        mamba3_mimo_phase1_wmma_hip<
            BLOCK, HILO, true, 2>
            <<<grid, BLOCK, 0, stream>>>(P);

    } else if (group_mode == 1) {

        mamba3_mimo_phase1_wmma_hip<
            BLOCK, HILO, true, 1>
            <<<grid, BLOCK, 0, stream>>>(P);

    } else {

        mamba3_mimo_phase1_wmma_hip<
            BLOCK, HILO, true, 0>
            <<<grid, BLOCK, 0, stream>>>(P);
    }
}

static bool m3_wmma_rdna4_supported() {

    int dev = -1;

    if (hipGetDevice(&dev) != hipSuccess) {
        return false;
    }

    hipDeviceProp_t prop{};

    if (hipGetDeviceProperties(
            &prop, dev) != hipSuccess) {
        return false;
    }

    return prop.warpSize == 32 &&
        (std::strncmp(
             prop.gcnArchName,
             "gfx1200", 7) == 0 ||
         std::strncmp(
             prop.gcnArchName,
             "gfx1201", 7) == 0);
}


template<m3_mode mode, int BLOCK, int SPLIT, int WS>
static void m3_launch_prefill_group(
    const m3_params & P,
    int group,
    size_t smem_ops,
    cudaStream_t stream
) {
    const dim3 grid(
        P.n_chunks * SPLIT,
        P.H,
        P.n_seqs
    );

    // P9.2: optional removal of the final token
    // barrier in the register-resident prefill.
    if constexpr (
        BLOCK == 256 &&
        SPLIT == 1 &&
        WS == 32
    ) {

        const char * sync_env = std::getenv(
            "OLALA_HIP_M3_PREFILL_SYNC_MASK"
        );

        const int sync_mask =
            sync_env ? std::atoi(sync_env) : 0;

        GGML_ASSERT(sync_mask >= 0 && sync_mask <= 3);

        if constexpr (mode == M3_PHASE1) {

            if ((sync_mask & 1) &&
                (group == 0 || group == 32)) {

                if (std::getenv(
                    "OLALA_HIP_M3_DEBUG")) {

                    fprintf(stderr,
                        "[M3 PREFILL P9.2] "
                        "PHASE=1 RELAX_SYNC=1\n");
                }

                if (P.rms_precomputed != nullptr) {
    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P9.3.2] PHASE=1 PRE_RMS=1\n");
    }
    if (P.coefs_precomputed != nullptr) {
    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P9.3.3] PHASE=1 PRE_COEFS=1\n");
    }
    {
    const char * rotary_env = std::getenv(
        "OLALA_HIP_M3_ROTARY_P1");
    const int rotary_mode = rotary_env
        ? std::atoi(rotary_env) : 0;
    GGML_ASSERT(rotary_mode >= 0 &&
                rotary_mode <= 2);

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.4] PHASE=1 ROTARY_MODE=%d\n",
            rotary_mode);
    }

    if (rotary_mode == 1) {
        {
    const char * product_env = std::getenv(
        "OLALA_HIP_M3_PRODUCT_P1");
    const bool product = product_env &&
        std::strcmp(product_env, "1") == 0;

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.5.1] PHASE=1 PREV_PRODUCT=%d\n",
            (int) product);
    }

    if (product) {
        {
    const char * static_env = std::getenv(
        "OLALA_HIP_M3_STATIC_P1");
    const bool enabled = static_env &&
        std::strcmp(static_env, "1") == 0;

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.6.2] PHASE=1 STATIC_OPERANDS=%d\n",
            (int) enabled);
    }

    if (enabled) {
        GGML_ASSERT(P.D_qk == 128 &&
                    P.D_v == 64 && P.R == 4);
        {
    const char * mask_env = std::getenv(
        "OLALA_HIP_M3_STATIC_MASK_P1");

    if (mask_env) {
        GGML_ASSERT(mask_env[0] >= '0' &&
                    mask_env[0] <= '7' &&
                    mask_env[1] == '\0');
    }

    const int static_mask = mask_env
        ? std::atoi(mask_env) : 7;

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.6.3] "
            "PHASE=1 STATIC_MASK=%d\n",
            static_mask);
    }

    switch (static_mask) {
        case 0:
            mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true, 0>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
            break;
        case 1:
            mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true, 1>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
            break;
        case 2:
            mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true, 2>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
            break;
        case 3:
            {
    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.9.1] "
            "PHASE=1 NORM_MODE=%d\n",
            P.norm_mode);
    }
    if (P.norm_mode == 1) {

        if constexpr (mode == M3_PHASE1) {

            const char* wmma_env =
                std::getenv(
                    "OLALA_HIP_M3_WMMA_P1");

            const int wmma_mode =
                wmma_env
                ? std::atoi(wmma_env) : 0;

            GGML_ASSERT(wmma_mode >= 0 &&
                        wmma_mode <= 4);

            if (wmma_mode != 0 &&
                P.D_qk == 128 &&
                P.D_v == 64 &&
                P.R == 4 &&
                P.n_ang == 32 &&
                P.coefs_precomputed != nullptr &&
                P.norm_precomputed != nullptr &&
                m3_wmma_rdna4_supported()) {


                const char* weight_env =
                    std::getenv(
                        "OLALA_HIP_M3_WMMA_WEIGHT");

                const int weight_mode =
                    weight_env
                    ? std::atoi(weight_env) : 0;

                GGML_ASSERT(weight_mode == 0 ||
                            weight_mode == 1);

                if (std::getenv(
                        "OLALA_HIP_M3_DEBUG")) {

                    fprintf(stderr,
                        "[M3 PREFILL P11.3.4] "
                        "WMMA_WEIGHT=%d\n",
                        weight_mode);
                }

                switch (wmma_mode) {

                    case 1:
                        m3_launch_wmma_weight<
                            128, true>(
                                P, grid, stream,
                                weight_mode != 0);
                        break;

                    case 2:
                        m3_launch_wmma_weight<
                            256, true>(
                                P, grid, stream,
                                weight_mode != 0);
                        break;

                    case 3:
                        m3_launch_wmma_weight<
                            128, false>(
                                P, grid, stream,
                                weight_mode != 0);
                        break;

                    case 4:
                        m3_launch_wmma_weight<
                            256, false>(
                                P, grid, stream,
                                weight_mode != 0);
                        break;
                }

                if (std::getenv(
                        "OLALA_HIP_M3_DEBUG")) {

                    fprintf(stderr,
                        "[M3 PREFILL P11.3.1] "
                        "PHASE=1 WMMA_MODE=%d\n",
                        wmma_mode);
                }

                return;
            }
        }

        mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true, 3, 0, 1>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
    } else if (P.norm_mode == 2) {
        mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true, 3, 0, 2>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
    } else {
        mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true, 3>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
    }
}
            break;
        case 4:
            mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true, 4>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
            break;
        case 5:
            mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true, 5>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
            break;
        case 6:
            mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true, 6>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
            break;
        case 7:
            mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true, 7>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
            break;
        default:
            GGML_ASSERT(false);
    }
}
    } else {
        mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1, true>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
    }
}
    } else {
        mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 1>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
    }
}
    } else if (rotary_mode == 2) {
        mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true, 2>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
    } else {
        mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true, true>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
    }
}
} else {
    mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true, true>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
}
} else {
    mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    32, false, 0, 0, 0, true>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
}

                return;
            }
        }

        if constexpr (mode == M3_PHASE3) {

            if ((sync_mask & 2) && group == 16) {

                const char * gate_env = std::getenv(
                    "OLALA_HIP_M3_PREFILL_GATE"
                );

                const char * reg_env = std::getenv(
                    "OLALA_HIP_M3_PREFILL_REG_MASK"
                );

                const char * pad_env = std::getenv(
                    "OLALA_HIP_M3_PREFILL_LDS_PAD"
                );

                const char * xor_env = std::getenv(
                    "OLALA_HIP_M3_PREFILL_LDS_XOR"
                );

                const int gate =
                    gate_env ? std::atoi(gate_env) : 0;

                const int reg_mask =
                    reg_env ? std::atoi(reg_env) : 0;

                const int pad =
                    pad_env ? std::atoi(pad_env) : 0;

                const int sw =
                    xor_env ? std::atoi(xor_env) : 0;

                if (gate == 1 &&
                    reg_mask == 14 &&
                    pad == 0 &&
                    sw == 0) {

                    if (std::getenv(
                        "OLALA_HIP_M3_DEBUG")) {

                        fprintf(stderr,
                            "[M3 PREFILL P9.2] "
                            "PHASE=3 RELAX_SYNC=1 "
                            "MASK=14\n");

                        fprintf(stderr,
                            "[M3 PREFILL P7.1] MASK=14\n");
                    }

                    if (P.rms_precomputed != nullptr) {
    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P9.3.2] PHASE=3 PRE_RMS=1\n");
    }
    if (P.coefs_precomputed != nullptr) {
    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P9.3.3] PHASE=3 PRE_COEFS=1\n");
    }
    {
    const char * rotary_env = std::getenv(
        "OLALA_HIP_M3_ROTARY_P3");
    const int rotary_mode = rotary_env
        ? std::atoi(rotary_env) : 0;
    GGML_ASSERT(rotary_mode >= 0 &&
                rotary_mode <= 2);

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.4] PHASE=3 ROTARY_MODE=%d\n",
            rotary_mode);
    }

    if (rotary_mode == 1) {
        {
    const char * product_env = std::getenv(
        "OLALA_HIP_M3_PRODUCT_P3");
    const bool product = product_env &&
        std::strcmp(product_env, "1") == 0;

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.5.1] PHASE=3 PREV_PRODUCT=%d\n",
            (int) product);
    }

    if (product) {
        {
    const char * static_env = std::getenv(
        "OLALA_HIP_M3_STATIC_P3");
    const bool enabled = static_env &&
        std::strcmp(static_env, "1") == 0;

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.6.2] PHASE=3 STATIC_OPERANDS=%d\n",
            (int) enabled);
    }

    if (enabled) {
        GGML_ASSERT(P.D_qk == 128 &&
                    P.D_v == 64 && P.R == 4);
        {
    const char * mask_env = std::getenv(
        "OLALA_HIP_M3_STATIC_MASK_P3");

    if (mask_env) {
        GGML_ASSERT(mask_env[0] >= '0' &&
                    mask_env[0] <= '7' &&
                    mask_env[1] == '\0');
    }

    const int static_mask = mask_env
        ? std::atoi(mask_env) : 7;

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.6.3] "
            "PHASE=3 STATIC_MASK=%d\n",
            static_mask);
    }

    switch (static_mask) {
        case 0:
            mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 0>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
            break;
        case 1:
            mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 1>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
            break;
        case 2:
            {
    const char * reduce_env = std::getenv(
        "OLALA_HIP_M3_REDUCE_MODE");

    const int reduce_mode = reduce_env
        ? std::atoi(reduce_env) : 0;

    GGML_ASSERT(reduce_mode >= 0 &&
                reduce_mode <= 3);

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.7.1] "
            "PHASE=3 REDUCE_MODE=%d\n",
            reduce_mode);
    }

    if (reduce_mode == 1) {
        mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 2, 1>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
    } else if (reduce_mode == 2) {
        mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 2, 2>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
    } else if (reduce_mode == 3) {

        if (std::getenv("OLALA_HIP_M3_DEBUG")) {
            fprintf(stderr,
                "[M3 PREFILL P10.7.3.1] "
                "PHASE=3 FUSED_REDUCTION=1\\n");
        }

        {
    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P10.9.1] "
            "PHASE=3 NORM_MODE=%d\n",
            P.norm_mode);
    }
    if (P.norm_mode == 1) {

        const char* angle_env = std::getenv(
            "OLALA_HIP_M3_P3_ANGLE_BATCH");

        int angle_batch =
            angle_env ? std::atoi(angle_env) : 0;

        GGML_ASSERT(
            angle_batch == 0 ||
            angle_batch == 2 ||
            angle_batch == 4 ||
            angle_batch == 8 ||
            angle_batch == 16 ||
            angle_batch == 32);

        // Only use the specialized layout when
        // the angle dimension is exactly 32.

        if (P.n_ang != 32) {
            angle_batch = 0;
        }

        if (std::getenv("OLALA_HIP_M3_DEBUG")) {

            fprintf(stderr,
                "[M3 PREFILL P12.2.1] "
                "P3_ANGLE_BATCH=%d\n",
                angle_batch);
        }


        const char * operand_batch_env =
            std::getenv(
                "OLALA_HIP_M3_P3_OPERAND_BATCH");

        int operand_batch =
            operand_batch_env
                ? std::atoi(operand_batch_env) : 0;

        GGML_ASSERT(
            operand_batch == 0 ||
            operand_batch == 2 ||
            operand_batch == 4);

        if (angle_batch != 32) {
            operand_batch = 0;
        }

        if (std::getenv("OLALA_HIP_M3_DEBUG")) {
            fprintf(stderr,
                "[P1231b] P3_OPERAND_BATCH=%d\n",
                operand_batch);
        }

        if (operand_batch == 0) {
        switch (angle_batch) {

        case 0:
            mamba3_mimo_prefill_vgpr<
                mode, BLOCK, SPLIT, WS,
                16, true, 0, 0, 14,
                true, true, true, 1, true,
                2, 3, 1, 0>
                <<<grid, BLOCK,
                   smem_ops, stream>>>(P);
            break;

        case 2:
            mamba3_mimo_prefill_vgpr<
                mode, BLOCK, SPLIT, WS,
                16, true, 0, 0, 14,
                true, true, true, 1, true,
                2, 3, 1, 2>
                <<<grid, BLOCK,
                   smem_ops, stream>>>(P);
            break;

        case 4:
            mamba3_mimo_prefill_vgpr<
                mode, BLOCK, SPLIT, WS,
                16, true, 0, 0, 14,
                true, true, true, 1, true,
                2, 3, 1, 4>
                <<<grid, BLOCK,
                   smem_ops, stream>>>(P);
            break;

        case 8:
            mamba3_mimo_prefill_vgpr<
                mode, BLOCK, SPLIT, WS,
                16, true, 0, 0, 14,
                true, true, true, 1, true,
                2, 3, 1, 8>
                <<<grid, BLOCK,
                   smem_ops, stream>>>(P);
            break;

        case 16:
            mamba3_mimo_prefill_vgpr<
                mode, BLOCK, SPLIT, WS,
                16, true, 0, 0, 14,
                true, true, true, 1, true,
                2, 3, 1, 16>
                <<<grid, BLOCK,
                   smem_ops, stream>>>(P);
            break;

        case 32:
            mamba3_mimo_prefill_vgpr<
                mode, BLOCK, SPLIT, WS,
                16, true, 0, 0, 14,
                true, true, true, 1, true,
                2, 3, 1, 32>
                <<<grid, BLOCK,
                   smem_ops, stream>>>(P);
            break;
        }
        } else {

            const char * compact_env =
                std::getenv(
                    "OLALA_HIP_M3_P3_COMPACT_LDS");

            const bool compact =
                compact_env &&
                std::strcmp(compact_env, "1") == 0;

            if (std::getenv("OLALA_HIP_M3_DEBUG")) {
                fprintf(stderr,
                    "[P1241] COMPACT_LDS=%d\n",
                    int(compact));
            }

            // Each token requires:
            // K/Q: 2*4*128 floats
            // V/Z: 2*4*64 floats
            // Total: 1536 floats.

            const size_t grouped_bytes =
                (size_t) operand_batch *
                1536 * sizeof(float);

            const size_t compact_bytes =
                smem_ops > grouped_bytes
                    ? smem_ops : grouped_bytes;

            if (operand_batch == 2) {

                if (compact) {

                    mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14,
                        true, true, true, 1, true,
                        2, 3, 1, 32, 2, true>
                        <<<grid, BLOCK,
                           compact_bytes, stream>>>(P);

                } else {

                    mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14,
                        true, true, true, 1, true,
                        2, 3, 1, 32, 2>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
                }

            } else {

                if (compact) {


                    const char * prep_env =
                        std::getenv(
                            "OLALA_HIP_M3_P3_PREP_GROUPS");

                    const int prep_groups =
                        prep_env ? std::atoi(prep_env) : 1;

                    GGML_ASSERT(
                        prep_groups == 1 ||
                        prep_groups == 2 ||
                        prep_groups == 4);

                    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
                        fprintf(stderr,
                            "[P1251] PREP_GROUPS=%d\n",
                            prep_groups);
                    }

                    switch (prep_groups) {
                        case 1:
                            mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14,
                        true, true, true, 1, true,
                        2, 3, 1, 32, 4, true>
                        <<<grid, BLOCK,
                           compact_bytes, stream>>>(P);
                            break;
                        case 2:
                            mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14,
                        true, true, true, 1, true,
                        2, 3, 1, 32, 4, true, 2>
                        <<<grid, BLOCK,
                           compact_bytes, stream>>>(P);
                            break;
                        case 4:
                            {
    const char * weight_env = std::getenv(
        "OLALA_HIP_M3_P3_OUTPUT_WEIGHT");

    const bool output_weight =
        weight_env &&
        std::strcmp(weight_env, "1") == 0;

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[P1263] OUTPUT_WEIGHT=%d\n",
            int(output_weight));
    }

    if (output_weight) {
mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14,
                        true, true, true, 1, true,
                        2, 3, 1, 32, 4, true, 4, true>
                        <<<grid, BLOCK,
                           compact_bytes, stream>>>(P);
    } else {
mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14,
                        true, true, true, 1, true,
                        2, 3, 1, 32, 4, true, 4>
                        <<<grid, BLOCK,
                           compact_bytes, stream>>>(P);
    }
}
                            break;
                    }


                } else {

                    mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14,
                        true, true, true, 1, true,
                        2, 3, 1, 32, 4>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
                }
            }
        }


    } else if (P.norm_mode == 2) {
        mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 2, 3, 2>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
    } else {
        mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 2, 3>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
    }
}

    } else {
        mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 2>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
    }
}
            break;
        case 3:
            mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 3>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
            break;
        case 4:
            mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 4>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
            break;
        case 5:
            mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 5>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
            break;
        case 6:
            mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 6>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
            break;
        case 7:
            mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true, 7>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
            break;
        default:
            GGML_ASSERT(false);
    }
}
    } else {
        mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1, true>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
    }
}
    } else {
        mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 1>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
    }
}
    } else if (rotary_mode == 2) {
        mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true, 2>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
    } else {
        mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true, true>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
    }
}
} else {
    mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true, true>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
}
} else {
    mamba3_mimo_prefill_vgpr<
                        mode, BLOCK, SPLIT, WS,
                        16, true, 0, 0, 14, true>
                        <<<grid, BLOCK,
                           smem_ops, stream>>>(P);
}

                    return;
                }
            }
        }
    }




    if constexpr (
        mode == M3_PHASE3 &&
        BLOCK == 256 &&
        SPLIT == 1 &&
        WS == 32
    ) {
        const char * gate =
            std::getenv("OLALA_HIP_M3_PREFILL_GATE");

        if (group == 16 &&
            gate && gate[0] == '1' &&
            gate[1] == '\0') {

            if (std::getenv("OLALA_HIP_M3_DEBUG")) {
                fprintf(stderr,
                    "[M3 PREFILL P4] PRECOMPUTED SiLU\n");
            }

            const char * pad_env =
                std::getenv(
                    "OLALA_HIP_M3_PREFILL_LDS_PAD"
                );

            const int pad = pad_env
                ? std::atoi(pad_env) : 0;

            GGML_ASSERT(
                pad == 0 ||
                pad == 1 ||
                pad == 16
            );

            // 2 V buffers + 1 Z buffer,
            // each containing R=4 ranks.
            const size_t padded_smem =
                smem_ops + 3*4*pad*sizeof(float);

            if (std::getenv("OLALA_HIP_M3_DEBUG")) {
                fprintf(stderr,
                    "[M3 PREFILL P5.1] PAD=%d LDS=%zu\n",
                    pad, padded_smem);
            }


            const char * xor_env =
                std::getenv(
                    "OLALA_HIP_M3_PREFILL_LDS_XOR"
                );

            const int sw = xor_env
                ? std::atoi(xor_env) : 0;

            GGML_ASSERT(
                sw == 0 ||
                sw == 4 ||
                sw == 8 ||
                sw == 16
            );

            GGML_ASSERT(sw == 0 || pad == 0);

            if (std::getenv("OLALA_HIP_M3_DEBUG")) {
                fprintf(stderr,
                    "[M3 PREFILL P5.2] XOR=%d PAD=%d\n",
                    sw, pad);
            }


            const char * reg_env =
                std::getenv(
                    "OLALA_HIP_M3_PREFILL_REG_MASK"
                );

            const int reg_mask = reg_env
                ? std::atoi(reg_env) : 0;

            GGML_ASSERT(
                reg_mask >= 0 && reg_mask <= 15 &&
                (!(reg_mask & 8) || !(reg_mask & 1))
            );

            if (reg_mask != 0) {

                GGML_ASSERT(pad == 0 && sw == 0);

                if (std::getenv(
                    "OLALA_HIP_M3_DEBUG")) {

                    fprintf(stderr,
                        "[M3 PREFILL P7.1] MASK=%d\n",
                        reg_mask);
                }

                switch (reg_mask) {

                    case 1:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 1>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;

                    case 2:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 2>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;

                    case 3:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 3>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;

                    case 4:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 4>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;

                    case 5:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 5>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;

                    case 6:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 6>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;

                    case 7:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 7>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;


                    case 8:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 8>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;

                    case 10:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 10>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;

                    case 12:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 12>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;

                    case 14:
                        mamba3_mimo_prefill_vgpr<
                            mode, BLOCK, SPLIT, WS,
                            16, true, 0, 0, 14>
                            <<<grid, BLOCK,
                               smem_ops, stream>>>(P);
                        return;
                    default:
                        GGML_ABORT(
                            "Invalid prefill register mask"
                        );
                }
            }

            if (sw == 4) {
                mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    16, true, 0, 4>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
                return;
            }

            if (sw == 8) {
                mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    16, true, 0, 8>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
                return;
            }

            if (sw == 16) {
                mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS,
                    16, true, 0, 16>
                    <<<grid, BLOCK,
                       smem_ops, stream>>>(P);
                return;
            }

            if (pad == 1) {
                mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS, 16, true, 1>
                    <<<grid, BLOCK,
                       padded_smem, stream>>>(P);
                return;
            }

            if (pad == 16) {
                mamba3_mimo_prefill_vgpr<
                    mode, BLOCK, SPLIT, WS, 16, true, 16>
                    <<<grid, BLOCK,
                       padded_smem, stream>>>(P);
                return;
            }

            mamba3_mimo_prefill_vgpr<
                mode, BLOCK, SPLIT, WS, 16, true>
                <<<grid, BLOCK, smem_ops, stream>>>(P);

            return;
        }
    }

    if (group == 0 || group == WS) {
        mamba3_mimo_prefill_vgpr<
            mode, BLOCK, SPLIT, WS, WS>
            <<<grid, BLOCK, smem_ops, stream>>>(P);
        return;
    }

    // Only instantiate configurations with complete
    // ownership of all recurrent state rows.
    if constexpr ((64 / SPLIT) % (BLOCK / 16) == 0) {
        if (group == 16) {
            mamba3_mimo_prefill_vgpr<
                mode, BLOCK, SPLIT, WS, 16>
                <<<grid, BLOCK, smem_ops, stream>>>(P);
            return;
        }
    }

    if constexpr ((64 / SPLIT) % (BLOCK / 8) == 0) {
        if (group == 8) {
            mamba3_mimo_prefill_vgpr<
                mode, BLOCK, SPLIT, WS, 8>
                <<<grid, BLOCK, smem_ops, stream>>>(P);
            return;
        }
    }

    if constexpr (WS == 64 &&
                  (64 / SPLIT) % (BLOCK / 32) == 0) {
        if (group == 32) {
            mamba3_mimo_prefill_vgpr<
                mode, BLOCK, SPLIT, WS, 32>
                <<<grid, BLOCK, smem_ops, stream>>>(P);
            return;
        }
    }

    GGML_ABORT("Invalid Mamba prefill logical group");
}

template<m3_mode mode, int BLOCK, int SPLIT>
static void m3_launch_prefill_vgpr_wave(
    const m3_params & P,
    int ws,
    size_t smem_ops,
    cudaStream_t stream
) {
    const char * env = std::getenv(
        mode == M3_PHASE1
        ? "OLALA_HIP_M3_PREFILL_GROUP_P1"
        : "OLALA_HIP_M3_PREFILL_GROUP_P3"
    );

    const int group = env ? std::atoi(env) : 0;

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P3] phase=%d "
            "T=%d block=%d split=%d "
            "wave=%d group=%d\n",
            mode == M3_PHASE1 ? 1 : 3,
            P.T, BLOCK, SPLIT, ws,
            group == 0 ? ws : group);
    }

    if (ws == 32) {
        m3_launch_prefill_group<
            mode, BLOCK, SPLIT, 32>(
            P, group, smem_ops, stream);
    } else if (ws == 64) {
        m3_launch_prefill_group<
            mode, BLOCK, SPLIT, 64>(
            P, group, smem_ops, stream);
    } else {
        GGML_ABORT("Unsupported Mamba wave size");
    }
}

template<m3_mode mode>
static bool m3_try_prefill_vgpr(
    const m3_params & P,
    size_t smem_ops,
    cudaStream_t stream
) {
    const char * env =
        std::getenv("OLALA_HIP_M3_PREFILL_VGPR");

    if (!env || env[0] != '1' || env[1] != '\0') {
        return false;
    }

    if (P.D_qk != 128 ||
        P.D_v != 64 ||
        P.R != 4) {
        return false;
    }

    const char * be =
        std::getenv("OLALA_HIP_M3_PREFILL_BLOCK");

    const char * se =
        std::getenv("OLALA_HIP_M3_PREFILL_SPLIT");

    const int block = be ? std::atoi(be) : 256;
    const int split = se ? std::atoi(se) : 2;

    int device = -1;
    int ws = 0;

    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(
            &ws, hipDeviceAttributeWarpSize,
            device) != hipSuccess) {
        GGML_ABORT("Cannot query GPU wave size");
    }

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {
        fprintf(stderr,
            "[M3 PREFILL P2] phase=%d T=%d "
            "block=%d split=%d wave=%d\n",
            mode == M3_PHASE1 ? 1 : 3,
            P.T, block, split, ws);
    }

    if (block == 128 && split == 1) {
        m3_launch_prefill_vgpr_wave<
            mode, 128, 1>(
            P, ws, smem_ops, stream);
        return true;
    }

    if (block == 128 && split == 2) {
        m3_launch_prefill_vgpr_wave<
            mode, 128, 2>(
            P, ws, smem_ops, stream);
        return true;
    }

    if (block == 128 && split == 4) {
        m3_launch_prefill_vgpr_wave<
            mode, 128, 4>(
            P, ws, smem_ops, stream);
        return true;
    }

    if (block == 128 && split == 8) {
        m3_launch_prefill_vgpr_wave<
            mode, 128, 8>(
            P, ws, smem_ops, stream);
        return true;
    }

    if (block == 256 && split == 1) {
        m3_launch_prefill_vgpr_wave<
            mode, 256, 1>(
            P, ws, smem_ops, stream);
        return true;
    }

    if (block == 256 && split == 2) {
        m3_launch_prefill_vgpr_wave<
            mode, 256, 2>(
            P, ws, smem_ops, stream);
        return true;
    }

    if (block == 256 && split == 4) {
        m3_launch_prefill_vgpr_wave<
            mode, 256, 4>(
            P, ws, smem_ops, stream);
        return true;
    }

    if (block == 256 && split == 8) {
        m3_launch_prefill_vgpr_wave<
            mode, 256, 8>(
            P, ws, smem_ops, stream);
        return true;
    }

    GGML_ABORT("Invalid Mamba prefill P2 config");
    return false;
}


#endif



#if defined(GGML_USE_HIP)

template<m3_mode mode, int SPLIT>
static __global__ void __launch_bounds__(M3_NTHREADS) mamba3_mimo_prefill_hip(const m3_params P) {

    static_assert(
        mode == M3_PHASE1 || mode == M3_PHASE3
    );

    constexpr bool state_in_smem = true;
    constexpr int RT = 4;

    const int h   = blockIdx.y;
    const int seq = blockIdx.z;
    const int nc = blockIdx.x / SPLIT;
    const int part = blockIdx.x % SPLIT;

    const int tid = threadIdx.x, nth = blockDim.x;
    const int lane = tid % WARP_SIZE, warp = tid / WARP_SIZE, nw = nth / WARP_SIZE;

    constexpr int R = RT;
    const int D_qk = P.D_qk, D_v = P.D_v, H = P.H, n_ang = P.n_ang;
    const int64_t SD = (int64_t) D_qk*D_v;

    const int rows = D_v / SPLIT;
    const int p_begin = part * rows;
    const int p_end = p_begin + rows;

    const int64_t SD_local =
        (int64_t) rows * D_qk;

    const int64_t state_offset =
        (int64_t) p_begin * D_qk;


    const int t0 = mode == M3_SERIAL ? 0   : nc*M3_CHUNK;
    const int tc = mode == M3_SERIAL ? P.T : min(M3_CHUNK, P.T - t0);
    const int64_t tok0 = (int64_t) seq*P.T;

    const float * s_in  = P.s_in  + seq*P.s_in_s;
    float       * s_out = P.s_out + seq*P.n_embd_s;
    float       * W     = mode == M3_SERIAL ? nullptr : P.wstate + (((int64_t) seq*H + h)*P.n_chunks + nc)*SD + state_offset;

    // shared: [ k x2 | q | v x2 | z | cs | sn | ang | rms | (S) ]
    extern __shared__ float smem[];
    float * kb  = smem;
    float * qb  = kb  + 2*R*D_qk;
    float * vb  = qb  + R*D_qk;
    float * zb  = vb  + 2*R*D_v;
    float * cs  = zb  + R*D_v;
    float * sn  = cs  + n_ang;
    float * ang = sn  + n_ang;
    float * rms = ang + n_ang;
    float * S   = state_in_smem ? rms + 2*R : (mode == M3_SERIAL ? s_out + h*SD : W);

    // initial state
    for (int64_t i = tid; i < SD_local; i += nth) {
        float s0;
        if constexpr (mode == M3_SERIAL) {
            s0 = s_in[h*SD + i];
        } else if constexpr (mode == M3_PHASE1) {
            s0 = 0.0f;
        } else {
            s0 = W[i]; // carry-in left by phase 2
        }
        if (state_in_smem || mode != M3_PHASE3) {
            S[i] = s0;
        }
    }
    if constexpr (mode == M3_SERIAL) {
        for (int i = tid; i < n_ang; i += nth) {
            ang[i] = s_in[P.off_A + h*n_ang + i];
        }
    }

    // previous token's k/v: from the cache at the sequence start, else rebuilt
    int prv = 1;
    if (t0 == 0) {
        for (int j = tid; j < R*D_qk; j += nth) {
            kb[prv*R*D_qk + j] = s_in[P.off_K + (int64_t) h*R*D_qk + j];
        }
        for (int j = tid; j < R*D_v; j += nth) {
            vb[prv*R*D_v + j] = s_in[P.off_V + (int64_t) h*R*D_v + j];
        }
    } else {
        const int64_t ptok = tok0 + t0 - 1;
        for (int i = tid; i < n_ang; i += nth) {
            float s, c;
            sincosf(P.ang[(ptok*H + h)*n_ang + i], &s, &c);
            cs[i] = c; sn[i] = s;
        }
        m3_rms(P, ptok, rms, R);
        __syncthreads();
        m3_build_operands(P, h, ptok, cs, sn, rms, kb + prv*R*D_qk, qb, vb + prv*R*D_v, zb, false);
    }
    __syncthreads();

    float pa = 1.0f; // running alpha product (phase 1)
    const float D_h = P.misc[H + h];
    const float * mo_h = P.mimo_o + (int64_t) h*R*D_v;

    for (int t = 0; t < tc; ++t) {
        const int64_t tok = tok0 + t0 + t;
        const int cur = prv ^ 1;
        constexpr bool want_y = mode != M3_PHASE1;

        #if defined(GGML_USE_HIP) && defined(OLALA_M3_WAVE_COEFS)
        const m3_coefs cf = [&]() {
            if constexpr (mode == M3_SERIAL) {
                return m3_token_coefs(P, h, tok);
            } else {
                return m3_token_coefs_wave(P, h, tok);
            }
        }();
#else
        const m3_coefs cf = m3_token_coefs(P, h, tok);
#endif
        if constexpr (mode == M3_PHASE1) {
            pa *= cf.alpha;
        }

        for (int i = tid; i < n_ang; i += nth) {
            float a;
            if constexpr (mode == M3_SERIAL) {
                a = m3_wrap(ang[i] + tanhf(P.pdyn[tok*P.pdyn_s + 2*R*D_qk + i])*3.14159265358979f*cf.dt);
                ang[i] = a;
            } else {
                a = P.ang[(tok*H + h)*n_ang + i];
            }
            float s, c;
            sincosf(a, &s, &c);
            cs[i] = c; sn[i] = s;
        }
        m3_rms(P, tok, rms, want_y ? 2*R : R);
        __syncthreads();

        float * k_c = kb + cur*R*D_qk;
        float * v_c = vb + cur*R*D_v;
        const float * k_p = kb + prv*R*D_qk;
        const float * v_p = vb + prv*R*D_v;
        m3_build_operands(P, h, tok, cs, sn, rms, k_c, qb, v_c, zb, want_y);
        __syncthreads();

        for (int p = p_begin + warp; p < p_end; p += nw) {
            float vc[R], vp[R], acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                vc[r]  = v_c[r*D_v + p];
                vp[r]  = v_p[r*D_v + p];
                acc[r] = 0.0f;
            }
            float * Sp = S + (int64_t) (p - p_begin)*D_qk;
            for (int d = lane; d < D_qk; d += WARP_SIZE) {
                float c_acc = 0.0f, p_acc = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    c_acc += vc[r]*k_c[r*D_qk + d];
                    p_acc += vp[r]*k_p[r*D_qk + d];
                }
                const float s = cf.alpha*Sp[d] + cf.beta*p_acc + cf.gamma*c_acc;
                Sp[d] = s;
                if constexpr (want_y) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r] += s*qb[r*D_qk + d];
                    }
                }
            }
            if constexpr (want_y) {
                float yp = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float o  = warp_reduce_sum(acc[r]) + D_h*vc[r];
                    const float zv = zb[r*D_v + p];
                    yp += mo_h[r*D_v + p]*o*(zv/(1.0f + expf(-zv)));
                }
                if (lane == 0) {
                    P.y[(tok*H + h)*D_v + p] = yp;
                }
            }
        }
        __syncthreads();
        prv = cur;
    }

    const bool last = mode == M3_SERIAL || (mode == M3_PHASE3 && nc == P.n_chunks - 1);
    if (last && part == 0) {
        // k/v of the last token feed the next ubatch's trapezoid term
        for (int j = tid; j < R*D_qk; j += nth) {
            s_out[P.off_K + (int64_t) h*R*D_qk + j] = kb[prv*R*D_qk + j];
        }
        for (int j = tid; j < R*D_v; j += nth) {
            s_out[P.off_V + (int64_t) h*R*D_v + j] = vb[prv*R*D_v + j];
        }
    }
    if constexpr (mode == M3_SERIAL) {
        for (int i = tid; i < n_ang; i += nth) {
            s_out[P.off_A + h*n_ang + i] = ang[i];
        }
        if constexpr (state_in_smem) {
            for (int64_t i = tid; i < SD_local; i += nth) {
                s_out[h*SD + i] = S[i];
            }
        }
    }
    if constexpr (mode == M3_PHASE1) {
        if constexpr (state_in_smem) {
            for (int64_t i = tid; i < SD_local; i += nth) {
                W[i] = S[i];
            }
        }
        if (tid == 0 && part == 0) {
            P.wdecay[((int64_t) seq*H + h)*P.n_chunks + nc] = pa;
        }
    }
}

template<m3_mode mode>
static void m3_launch_prefill_hip(
    const m3_params & P,
    int split,
    int block,
    size_t smem_ops,
    size_t smem_state,
    cudaStream_t stream
) {
    const dim3 grid(
        P.n_chunks * split,
        P.H,
        P.n_seqs
    );

    const size_t smem =
        smem_ops + smem_state / split;

    switch (split) {

        case 1:
            mamba3_mimo_prefill_hip<mode, 1>
                <<<grid, block, smem, stream>>>(P);
            return;

        case 2:
            mamba3_mimo_prefill_hip<mode, 2>
                <<<grid, block, smem, stream>>>(P);
            return;

        case 4:
            mamba3_mimo_prefill_hip<mode, 4>
                <<<grid, block, smem, stream>>>(P);
            return;

        case 8:
            mamba3_mimo_prefill_hip<mode, 8>
                <<<grid, block, smem, stream>>>(P);
            return;

        default:
            GGML_ABORT("Invalid HIP prefill split");
    }
}


#endif



// per-token wrapped rotary phases for the chunked path; one block per (head, seq)


#if defined(GGML_USE_HIP)

template<int BLOCK, int SPLIT>
static __global__ __launch_bounds__(BLOCK)
void mamba3_mimo_decode_hip(const m3_params P) {

    constexpr int R = 4;
    constexpr int Q = 128;
    constexpr int V = 64;
    constexpr int A = Q / 4;
    constexpr int SD = Q * V;
    constexpr int ROWS = V / SPLIT;

    static_assert(V % SPLIT == 0);
    static_assert(BLOCK % 64 == 0);

    const int ws = warpSize;
    const int tid = threadIdx.x;
    const int lane = tid % ws;
    const int wave = tid / ws;
    const int nw = BLOCK / ws;

    const int part = blockIdx.x;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;

    const int64_t tok = seq;

    const float * si =
        P.s_in + (int64_t) seq * P.s_in_s;

    float * so =
        P.s_out + (int64_t) seq * P.n_embd_s;

    const float * kp =
        si + P.off_K + (int64_t) h * R * Q;

    const float * vp =
        si + P.off_V + (int64_t) h * R * V;

    const float * state_in =
        si + (int64_t) h * SD;

    float * state_out =
        so + (int64_t) h * SD;

    __shared__ float kc[R * Q];
    __shared__ float qb[R * Q];
    __shared__ float vc[R * V];
    __shared__ float zb[R * V];
    __shared__ float cs[A];
    __shared__ float sn[A];
    __shared__ float rms[2 * R];

    const m3_coefs cf =
        m3_token_coefs(P, h, tok);

    const float * pd =
        P.pdyn + tok * P.pdyn_s;

    for (int i = tid; i < A; i += BLOCK) {

        const float a = m3_wrap(
            si[P.off_A + h * A + i] +
            tanhf(pd[2 * R * Q + i]) *
            3.14159265358979f * cf.dt
        );

        float sa, ca;
        sincosf(a, &sa, &ca);

        cs[i] = ca;
        sn[i] = sa;

        if (part == 0) {
            so[P.off_A + h * A + i] = a;
        }
    }

    for (int g = wave; g < 2 * R; g += nw) {

        float sum = 0.0f;

        for (int d = lane; d < Q; d += ws) {
            const float x = pd[g * Q + d];
            sum += x * x;
        }

        for (int off = ws / 2; off > 0; off /= 2) {
            sum += __shfl_down(sum, off, ws);
        }

        if (lane == 0) {
            rms[g] = rsqrtf(sum / Q + P.eps);
        }
    }

    __syncthreads();

    m3_build_operands(
        P, h, tok,
        cs, sn, rms,
        kc, qb, vc, zb, true
    );

    __syncthreads();

    if (part == 0) {

        for (int j = tid; j < R * Q; j += BLOCK) {
            so[P.off_K + (int64_t) h * R * Q + j]
                = kc[j];
        }

        for (int j = tid; j < R * V; j += BLOCK) {
            so[P.off_V + (int64_t) h * R * V + j]
                = vc[j];
        }
    }

    const float D_h = P.misc[P.H + h];

    const float * mo =
        P.mimo_o + (int64_t) h * R * V;

    for (int p = part * ROWS + wave;
         p < (part + 1) * ROWS;
         p += nw) {

        float vcur[R], vprev[R], acc[R];

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            vcur[r] = vc[r * V + p];
            vprev[r] = vp[r * V + p];
            acc[r] = 0.0f;
        }

        const int row = p * Q;

        for (int d = lane; d < Q; d += ws) {

            float ca = 0.0f;
            float pa = 0.0f;

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                ca += vcur[r] * kc[r * Q + d];
                pa += vprev[r] * kp[r * Q + d];
            }

            const float st =
                cf.alpha * state_in[row + d] +
                cf.beta * pa +
                cf.gamma * ca;

            state_out[row + d] = st;

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r] += st * qb[r * Q + d];
            }
        }

        float yp = 0.0f;

        #pragma unroll
        for (int r = 0; r < R; ++r) {

            float sum = acc[r];

            for (int off = ws / 2; off > 0; off /= 2) {
                sum += __shfl_down(sum, off, ws);
            }

            if (lane == 0) {
                const float o = sum + D_h * vcur[r];
                const float z = zb[r * V + p];

                yp += mo[r * V + p] *
                    o * (z / (1.0f + expf(-z)));
            }
        }

        if (lane == 0) {
            P.y[(tok * P.H + h) * V + p] = yp;
        }
    }
}

template<int BLOCK, int SPLIT, int MASK, int GROUP = 0>
static __global__ __launch_bounds__(BLOCK)
void mamba3_mimo_decode_hip_vgpr(const m3_params P) {

    constexpr int R = 4;
    constexpr int Q = 128;
    constexpr int V = 64;
    constexpr int A = Q / 4;
    constexpr int SD = Q * V;
    constexpr int ROWS = V / SPLIT;

    static_assert(V % SPLIT == 0);
    static_assert(BLOCK % 64 == 0);

    const int ws = warpSize;

    static_assert(
        GROUP == 0 || GROUP == 8 ||
        GROUP == 16 || GROUP == 32
    );

    constexpr int MAX_ITEMS =
        Q / (GROUP == 0 ? 32 : GROUP);

    const int group_size =
        GROUP == 0 ? ws : GROUP;

    const int row_lane =
        threadIdx.x % group_size;

    const int row_group =
        threadIdx.x / group_size;

    const int row_ngroups =
        BLOCK / group_size;

    float kp_reg[MAX_ITEMS][R];
    float kc_reg[MAX_ITEMS][R];
    float qb_reg[MAX_ITEMS][R];
    const int tid = threadIdx.x;
    const int lane = tid % ws;
    const int wave = tid / ws;
    const int nw = BLOCK / ws;

    const int part = blockIdx.x;
    const int h = blockIdx.y;
    const int seq = blockIdx.z;

    const int64_t tok = seq;

    const float * si =
        P.s_in + (int64_t) seq * P.s_in_s;

    float * so =
        P.s_out + (int64_t) seq * P.n_embd_s;

    const float * kp =
        si + P.off_K + (int64_t) h * R * Q;

    const float * vp =
        si + P.off_V + (int64_t) h * R * V;

    const float * state_in =
        si + (int64_t) h * SD;

    float * state_out =
        so + (int64_t) h * SD;

    __shared__ float kc[R * Q];
    __shared__ float qb[R * Q];
    __shared__ float vc[R * V];
    __shared__ float zb[R * V];
    __shared__ float cs[A];
    __shared__ float sn[A];
    __shared__ float rms[2 * R];

    const m3_coefs cf =
        m3_token_coefs(P, h, tok);

    const float * pd =
        P.pdyn + tok * P.pdyn_s;

    for (int i = tid; i < A; i += BLOCK) {

        const float a = m3_wrap(
            si[P.off_A + h * A + i] +
            tanhf(pd[2 * R * Q + i]) *
            3.14159265358979f * cf.dt
        );

        float sa, ca;
        sincosf(a, &sa, &ca);

        cs[i] = ca;
        sn[i] = sa;

        if (part == 0) {
            so[P.off_A + h * A + i] = a;
        }
    }

    for (int g = wave; g < 2 * R; g += nw) {

        float sum = 0.0f;

        for (int d = lane; d < Q; d += ws) {
            const float x = pd[g * Q + d];
            sum += x * x;
        }

        for (int off = ws / 2; off > 0; off /= 2) {
            sum += __shfl_down(sum, off, ws);
        }

        if (lane == 0) {
            rms[g] = rsqrtf(sum / Q + P.eps);
        }
    }

    __syncthreads();

    m3_build_operands(
        P, h, tok,
        cs, sn, rms,
        kc, qb, vc, zb, true
    );

    __syncthreads();

    if (part == 0) {

        for (int j = tid; j < R * Q; j += BLOCK) {
            so[P.off_K + (int64_t) h * R * Q + j]
                = kc[j];
        }

        for (int j = tid; j < R * V; j += BLOCK) {
            so[P.off_V + (int64_t) h * R * V + j]
                = vc[j];
        }
    }

    const float D_h = P.misc[P.H + h];

    const float * mo =
        P.mimo_o + (int64_t) h * R * V;

    // Optional operand preloading.
    #pragma unroll
    for (int j = 0; j < MAX_ITEMS; ++j) {
        const int d = row_lane + j * group_size;

        if (d < Q) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if constexpr (MASK & 1) {
                    kp_reg[j][r] = kp[r * Q + d];
                }
                if constexpr (MASK & 2) {
                    kc_reg[j][r] = kc[r * Q + d];
                }
                if constexpr (MASK & 4) {
                    qb_reg[j][r] = qb[r * Q + d];
                }
            }
        }
    }

    for (int p = part * ROWS + row_group;
         p < (part + 1) * ROWS;
         p += row_ngroups) {

        float vcur[R], vprev[R], acc[R];

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            vcur[r] = vc[r * V + p];
            vprev[r] = vp[r * V + p];
            acc[r] = 0.0f;
        }

        const int row = p * Q;

        #pragma unroll
        for (int j = 0; j < MAX_ITEMS; ++j) {
            const int d = row_lane + j * group_size;

            if (d >= Q) {
                continue;
            }

            float ca = 0.0f;
            float pa = 0.0f;

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float kcv = (MASK & 2)
                    ? kc_reg[j][r] : kc[r * Q + d];

                const float kpv = (MASK & 1)
                    ? kp_reg[j][r] : kp[r * Q + d];

                ca += vcur[r] * kcv;
                pa += vprev[r] * kpv;
            }

            const float st =
                cf.alpha * state_in[row + d] +
                cf.beta * pa +
                cf.gamma * ca;

            state_out[row + d] = st;

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float qv = (MASK & 4)
                    ? qb_reg[j][r] : qb[r * Q + d];

                acc[r] += st * qv;
            }
        }

        float yp = 0.0f;

        #pragma unroll
        for (int r = 0; r < R; ++r) {

            float sum = acc[r];

            for (int off = group_size / 2; off > 0; off /= 2) {
                sum += __shfl_down(sum, off, group_size);
            }

            if (row_lane == 0) {
                const float o = sum + D_h * vcur[r];
                const float z = zb[r * V + p];

                yp += mo[r * V + p] *
                    o * (z / (1.0f + expf(-z)));
            }
        }

        if (row_lane == 0) {
            P.y[(tok * P.H + h) * V + p] = yp;
        }
    }
}


template<int SPLIT>
static bool m3_launch_decode_vgpr(
    const m3_params & P,
    int mask,
    cudaStream_t stream
) {
    constexpr int BLOCK = 256;
    const dim3 grid(SPLIT, P.H, P.n_seqs);

    // OLALA M3 V4 logical wave groups.
    const char * ge =
        std::getenv("OLALA_HIP_M3_GROUP");

    const int group = ge ? std::atoi(ge) : 0;

    if (group != 0) {

        if (mask != 1 && mask != 8) {
            GGML_ABORT("Mamba V4 requires mask 1 or 8");
        }

        if (std::getenv("OLALA_HIP_M3_DEBUG")) {
            fprintf(stderr,
                "[M3 V4] group=%d mask=%d "
                "block=256 split=%d\n",
                group, mask, SPLIT);
        }


        if (group == 8) {
            if (mask == 1) {
                mamba3_mimo_decode_hip_vgpr<
                    BLOCK, SPLIT, 1, 8>
                    <<<grid, BLOCK, 0, stream>>>(P);
            } else {
                mamba3_mimo_decode_hip_vgpr<
                    BLOCK, SPLIT, 0, 8>
                    <<<grid, BLOCK, 0, stream>>>(P);
            }
            return true;
        }

        if (group == 16) {
            if (mask == 1) {
                mamba3_mimo_decode_hip_vgpr<
                    BLOCK, SPLIT, 1, 16>
                    <<<grid, BLOCK, 0, stream>>>(P);
            } else {
                mamba3_mimo_decode_hip_vgpr<
                    BLOCK, SPLIT, 0, 16>
                    <<<grid, BLOCK, 0, stream>>>(P);
            }
            return true;
        }

        if (group == 32) {
            if (mask == 1) {
                mamba3_mimo_decode_hip_vgpr<
                    BLOCK, SPLIT, 1, 32>
                    <<<grid, BLOCK, 0, stream>>>(P);
            } else {
                mamba3_mimo_decode_hip_vgpr<
                    BLOCK, SPLIT, 0, 32>
                    <<<grid, BLOCK, 0, stream>>>(P);
            }
            return true;
        }

        GGML_ABORT("Invalid Mamba V4 group size");
    }

    // Mask 8 isolates loop unrolling without preloading.
    if (mask == 8) {
        mamba3_mimo_decode_hip_vgpr<BLOCK, SPLIT, 0>
            <<<grid, BLOCK, 0, stream>>>(P);
        return true;
    }

    switch (mask) {

        case 1:
            mamba3_mimo_decode_hip_vgpr<BLOCK, SPLIT, 1>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        case 2:
            mamba3_mimo_decode_hip_vgpr<BLOCK, SPLIT, 2>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        case 3:
            mamba3_mimo_decode_hip_vgpr<BLOCK, SPLIT, 3>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        case 4:
            mamba3_mimo_decode_hip_vgpr<BLOCK, SPLIT, 4>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        case 5:
            mamba3_mimo_decode_hip_vgpr<BLOCK, SPLIT, 5>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        case 6:
            mamba3_mimo_decode_hip_vgpr<BLOCK, SPLIT, 6>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        case 7:
            mamba3_mimo_decode_hip_vgpr<BLOCK, SPLIT, 7>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        default:
            return false;
    }
}


template<int BLOCK>
static bool m3_launch_decode_hip(
    const m3_params & P,
    int split,
    cudaStream_t stream
) {
    const dim3 grid(split, P.H, P.n_seqs);

    switch (split) {
        case 1:
            mamba3_mimo_decode_hip<BLOCK, 1>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;
        case 2:
            mamba3_mimo_decode_hip<BLOCK, 2>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;
        case 4:
            mamba3_mimo_decode_hip<BLOCK, 4>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;
        case 8:
            mamba3_mimo_decode_hip<BLOCK, 8>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;
        default:
            return false;
    }
}

#endif

static __global__ void mamba3_mimo_angles_cuda(const m3_params P) {
    const int h = blockIdx.x, seq = blockIdx.y;
    const int R = P.R, D_qk = P.D_qk, H = P.H, n_ang = P.n_ang;
    for (int i = threadIdx.x; i < n_ang; i += blockDim.x) {
        float a = P.s_in[seq*P.s_in_s + P.off_A + h*n_ang + i];
        for (int t = 0; t < P.T; ++t) {
            const int64_t tok = (int64_t) seq*P.T + t;
            const m3_coefs cf = m3_token_coefs(P, h, tok);
            a = m3_wrap(a + tanhf(P.pdyn[tok*P.pdyn_s + 2*R*D_qk + i])*3.14159265358979f*cf.dt);
            P.ang[(tok*H + h)*n_ang + i] = a;
        }
        P.s_out[seq*P.n_embd_s + P.off_A + h*n_ang + i] = a;
    }
}

#if defined(GGML_USE_HIP)


// P9.3.4: independent coefficient preparation.
// No temporal dependency between token/head pairs.
static __global__ void
mamba3_mimo_coefs_parallel_hip(
        const m3_params P,
        float * coefs_out) {

    const int64_t idx =
        (int64_t) blockIdx.x * blockDim.x
        + threadIdx.x;

    const int64_t count =
        (int64_t) P.T * P.n_seqs * P.H;

    if (idx >= count) {
        return;
    }

    const int h = idx % P.H;
    const int64_t tok = idx / P.H;

    const m3_coefs cf =
        m3_token_coefs(P, h, tok);

    float * dst = coefs_out + idx*3;

    dst[0] = cf.alpha;
    dst[1] = cf.beta;
    dst[2] = cf.gamma;
}

// P9.3.5: parallel coefficients + dt.
static __global__ void
mamba3_mimo_coefs_parallel_dt_hip(
        const m3_params P,
        float * coefs_out,
        float * dt_out) {

    const int64_t idx =
        (int64_t) blockIdx.x * blockDim.x
        + threadIdx.x;

    const int64_t count =
        (int64_t) P.T * P.n_seqs * P.H;

    if (idx >= count) {
        return;
    }

    const int h = idx % P.H;
    const int64_t tok = idx / P.H;

    const m3_coefs cf =
        m3_token_coefs(P, h, tok);

    float * dst = coefs_out + idx*3;

    dst[0] = cf.alpha;
    dst[1] = cf.beta;
    dst[2] = cf.gamma;
    dt_out[idx] = cf.dt;
}


// P9.3.5: angles using precomputed dt.
static __global__ void mamba3_mimo_angles_dt_hip(const m3_params P,
        const float * dt_in) {
    const int h = blockIdx.x, seq = blockIdx.y;
    const int R = P.R, D_qk = P.D_qk, H = P.H, n_ang = P.n_ang;
    for (int i = threadIdx.x; i < n_ang; i += blockDim.x) {
        float a = P.s_in[seq*P.s_in_s + P.off_A + h*n_ang + i];
        for (int t = 0; t < P.T; ++t) {
            const int64_t tok = (int64_t) seq*P.T + t;
            const float dt = dt_in[tok*H + h];
            a = m3_wrap(a + tanhf(P.pdyn[tok*P.pdyn_s + 2*R*D_qk + i])*3.14159265358979f*dt);
            P.ang[(tok*H + h)*n_ang + i] = a;
        }
        P.s_out[seq*P.n_embd_s + P.off_A + h*n_ang + i] = a;
    }
}

// P9.3.6: precomputed angle factors.
static __global__ void mamba3_mimo_angles_dt_tanh_hip(const m3_params P,
        const float * dt_in,
        const float * tanh_in) {
    const int h = blockIdx.x, seq = blockIdx.y;
    const int H = P.H, n_ang = P.n_ang;
    for (int i = threadIdx.x; i < n_ang; i += blockDim.x) {
        float a = P.s_in[seq*P.s_in_s + P.off_A + h*n_ang + i];
        for (int t = 0; t < P.T; ++t) {
            const int64_t tok = (int64_t) seq*P.T + t;
            const float dt = dt_in[tok*H + h];
            a = m3_wrap(a + tanh_in[tok*n_ang + i]*dt);
            P.ang[(tok*H + h)*n_ang + i] = a;
        }
        P.s_out[seq*P.n_embd_s + P.off_A + h*n_ang + i] = a;
    }
}


static __global__ void
mamba3_mimo_angles_coefs_hip(
        const m3_params P,
        float * coefs_out) {

    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int i = threadIdx.x;

    const int R = P.R;
    const int D_qk = P.D_qk;
    const int H = P.H;
    const int n_ang = P.n_ang;

    float a = P.s_in[
        seq*P.s_in_s +
        P.off_A + h*n_ang + i
    ];

    for (int t = 0; t < P.T; ++t) {

        const int64_t tok =
            (int64_t) seq*P.T + t;

        float dt = 0.0f;

        if (i == 0) {

            const m3_coefs cf =
                m3_token_coefs(P, h, tok);

            dt = cf.dt;

            float * dst =
                coefs_out + (tok*H + h)*3;

            dst[0] = cf.alpha;
            dst[1] = cf.beta;
            dst[2] = cf.gamma;
        }

        dt = __shfl(dt, 0, 32);

        a = m3_wrap(
            a +
            tanhf(
                P.pdyn[
                    tok*P.pdyn_s +
                    2*R*D_qk + i
                ]
            )*3.14159265358979f*dt
        );

        P.ang[
            (tok*H + h)*n_ang + i
        ] = a;
    }

    P.s_out[
        seq*P.n_embd_s +
        P.off_A + h*n_ang + i
    ] = a;
}

#endif // GGML_USE_HIP



// phase 2: serial scan over chunks; leaves each chunk's carry-in in the
// workspace and writes the final state
template <bool state_in_smem>
static __global__ void mamba3_mimo_chunk_scan_cuda(const m3_params P) {
    const int h = blockIdx.x, seq = blockIdx.y;
    const int tid = threadIdx.x, nth = blockDim.x;
    const int64_t SD = (int64_t) P.D_qk*P.D_v;

    const float * S_init = P.s_in  + seq*P.s_in_s   + h*SD;
    float       * S_out  = P.s_out + seq*P.n_embd_s + h*SD;

    extern __shared__ float smem[];
    float * S = state_in_smem ? smem : S_out;

    // each thread owns a fixed subset of state elements: no syncs needed
    for (int64_t i = tid; i < SD; i += nth) {
        S[i] = S_init[i];
    }
    for (int n = 0; n < P.n_chunks; ++n) {
        float     * W  = P.wstate + (((int64_t) seq*P.H + h)*P.n_chunks + n)*SD;
        const float pa = P.wdecay[((int64_t) seq*P.H + h)*P.n_chunks + n];
        for (int64_t i = tid; i < SD; i += nth) {
            const float local = W[i];
            W[i] = S[i];
            S[i] = pa*S[i] + local;
        }
    }
    if constexpr (state_in_smem) {
        for (int64_t i = tid; i < SD; i += nth) {
            S_out[i] = S[i];
        }
    }
}

#if defined(GGML_USE_HIP)

// P10.2.1: register-resident inter-chunk scan.
// Independent state partitions, no LDS or barriers.

template<int BLOCK, int SPLIT>
static __global__ void
mamba3_mimo_chunk_scan_vgpr_hip(
        const m3_params P) {

    constexpr int SD = 128 * 64;

    static_assert(
        SD % (BLOCK*SPLIT) == 0,
        "Invalid state partition"
    );

    constexpr int PART = SD / SPLIT;
    constexpr int ITEMS = PART / BLOCK;

    const int h = blockIdx.x;
    const int seq = blockIdx.y;
    const int part = blockIdx.z;
    const int tid = threadIdx.x;

    const int offset = part*PART + tid;

    const float * S_init =
        P.s_in +
        (int64_t) seq*P.s_in_s +
        (int64_t) h*SD;

    float * S_out =
        P.s_out +
        (int64_t) seq*P.n_embd_s +
        (int64_t) h*SD;

    const int64_t chunk_base =
        ((int64_t) seq*P.H + h)
        * P.n_chunks;

    float state[ITEMS];

    // Adjacent threads access adjacent state elements.
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {

        const int i = offset + j*BLOCK;

        state[j] = S_init[i];
    }

    // Keep the original temporal order.
    for (int n = 0; n < P.n_chunks; ++n) {

        float * W =
            P.wstate +
            (chunk_base + n)*SD;

        const float pa =
            P.wdecay[chunk_base + n];

        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {

            const int i = offset + j*BLOCK;

            const float local = W[i];

            W[i] = state[j];

            state[j] = pa*state[j] + local;
        }
    }

    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {

        const int i = offset + j*BLOCK;

        S_out[i] = state[j];
    }
}

template<int BLOCK>
static bool m3_launch_chunk_scan_vgpr(
        const m3_params & P,
        int split,
        cudaStream_t stream) {

    const dim3 grid(P.H, P.n_seqs, split);

    switch (split) {

        case 1:
            mamba3_mimo_chunk_scan_vgpr_hip
                <BLOCK, 1>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        case 2:
            mamba3_mimo_chunk_scan_vgpr_hip
                <BLOCK, 2>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        case 4:
            mamba3_mimo_chunk_scan_vgpr_hip
                <BLOCK, 4>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        case 8:
            mamba3_mimo_chunk_scan_vgpr_hip
                <BLOCK, 8>
                <<<grid, BLOCK, 0, stream>>>(P);
            return true;

        default:
            return false;
    }
}

static bool m3_try_chunk_scan_vgpr(
        const m3_params & P,
        cudaStream_t stream) {

    const char * enabled =
        std::getenv(
            "OLALA_HIP_M3_SCAN_VGPR"
        );

    if (!enabled ||
        std::strcmp(enabled, "1") != 0) {

        return false;
    }

    // First specialization: current OLALA dimensions.
    if (P.D_qk != 128 || P.D_v != 64) {
        return false;
    }

    const char * block_env =
        std::getenv(
            "OLALA_HIP_M3_SCAN_BLOCK"
        );

    const char * split_env =
        std::getenv(
            "OLALA_HIP_M3_SCAN_SPLIT"
        );

    const int block =
        block_env ? std::atoi(block_env) : 256;

    const int split =
        split_env ? std::atoi(split_env) : 4;

    GGML_ASSERT(block == 128 || block == 256);

    GGML_ASSERT(
        split == 1 || split == 2 ||
        split == 4 || split == 8
    );

    if (std::getenv("OLALA_HIP_M3_DEBUG")) {

        fprintf(stderr,
            "[M3 PREFILL P10.2.1] "
            "SCAN_VGPR=1 BLOCK=%d SPLIT=%d "
            "HEADS=%d SEQS=%d CHUNKS=%d "
            "ITEMS=%d\n",
            block, split,
            P.H, P.n_seqs, P.n_chunks,
            8192/(block*split));
    }

    if (block == 128) {
        return m3_launch_chunk_scan_vgpr<128>(
            P, split, stream
        );
    }

    return m3_launch_chunk_scan_vgpr<256>(
        P, split, stream
    );
}

#endif // GGML_USE_HIP



template <m3_mode mode, int RT>
static void m3_launch_r(const m3_params & P, dim3 grid, size_t smem_ops, size_t smem_state, bool in_smem, cudaStream_t stream) {
    if (in_smem) {
        // the limit is raised once per device: use the maximum, the size depends on the shape
        CUDA_SET_SHARED_MEMORY_LIMIT((mamba3_mimo_scan_cuda<mode, true, RT>), ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo);
        mamba3_mimo_scan_cuda<mode, true, RT><<<grid, M3_NTHREADS, smem_ops + smem_state, stream>>>(P);
    } else {
        mamba3_mimo_scan_cuda<mode, false, RT><<<grid, M3_NTHREADS, smem_ops, stream>>>(P);
    }
}

template <m3_mode mode>
static void m3_launch(const m3_params & P, dim3 grid, size_t smem_ops, size_t smem_state, bool in_smem, cudaStream_t stream) {
    switch (P.R) {
        case 1: m3_launch_r<mode, 1>(P, grid, smem_ops, smem_state, in_smem, stream); break;
        case 2: m3_launch_r<mode, 2>(P, grid, smem_ops, smem_state, in_smem, stream); break;
        case 4: m3_launch_r<mode, 4>(P, grid, smem_ops, smem_state, in_smem, stream); break;
        case 8: m3_launch_r<mode, 8>(P, grid, smem_ops, smem_state, in_smem, stream); break;
        default: GGML_ABORT("mamba3_mimo: unsupported MIMO rank %d", P.R);
    }
}

void ggml_cuda_op_mamba3_mimo(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * pdyn   = dst->src[0];
    const ggml_tensor * pstat  = dst->src[1];
    const ggml_tensor * state  = dst->src[7];

    m3_params P = {};
    P.D_qk  = (int) dst->src[2]->ne[0];
    P.R     = (int) dst->src[4]->ne[1];
    P.H     = (int) dst->src[4]->ne[2];
    P.D_v   = (int) dst->src[4]->ne[0];
    P.n_ang = P.D_qk/4;
    GGML_ASSERT(P.R <= M3_MAX_R);

    const int64_t n_tok = pdyn->ne[1];
    P.n_seqs = (int) state->ne[1];
    P.T      = (int) (n_tok / P.n_seqs);

    for (int i = 2; i < 7; ++i) {
        GGML_ASSERT(ggml_is_contiguous(dst->src[i]));
    }
    GGML_ASSERT(pdyn->nb[0] == sizeof(float) && pstat->nb[0] == sizeof(float) && state->nb[0] == sizeof(float));

    P.pdyn   = (const float *) pdyn->data;   P.pdyn_s  = pdyn->nb[1]/sizeof(float);
    P.pstat  = (const float *) pstat->data;  P.pstat_s = pstat->nb[1]/sizeof(float);
    P.bias   = (const float *) dst->src[2]->data;
    P.mxz    = (const float *) dst->src[3]->data;
    P.mimo_o = (const float *) dst->src[4]->data;
    P.norms  = (const float *) dst->src[5]->data;
    P.misc   = (const float *) dst->src[6]->data;
    P.s_in   = (const float *) state->data;  P.s_in_s  = state->nb[1]/sizeof(float);

    P.off_K    = (int64_t) P.H*P.D_v*P.D_qk;
    P.off_V    = P.off_K + (int64_t) P.H*P.R*P.D_qk;
    P.off_A    = P.off_V + (int64_t) P.H*P.R*P.D_v;
    P.n_embd_s = P.off_A + (int64_t) P.H*P.n_ang;

    P.y     = (float *) dst->data;
    P.s_out = P.y + (int64_t) P.D_v*P.H*n_tok;

    P.eps     = ggml_get_op_params_f32(dst, 0);
    P.a_floor = ggml_get_op_params_f32(dst, 1);

    cudaStream_t stream = ctx.stream();

    const size_t smem_ops   = (size_t) (3*P.R*P.D_qk + 3*P.R*P.D_v + 3*P.n_ang + 2*P.R)*sizeof(float);
    const size_t smem_state = (size_t) P.D_qk*P.D_v*sizeof(float);
    const size_t smem_max   = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    GGML_ASSERT(smem_ops <= 48*1024);
    const bool in_smem = smem_ops + smem_state <= smem_max;



#if defined(GGML_USE_HIP)

    const char * decode_env =
        std::getenv("OLALA_HIP_M3_DECODE");

    const bool native_decode =
        decode_env &&
        decode_env[0] == '1' &&
        decode_env[1] == '\0';

    if (native_decode &&
        P.T == 1 &&
        P.D_qk == 128 &&
        P.D_v == 64 &&
        P.R == 4) {

        const char * se =
            std::getenv("OLALA_HIP_M3_SPLIT");

        const char * be =
            std::getenv("OLALA_HIP_M3_BLOCK");

        // OLALA M3 V2.1 tuning.
        // Hardware-specific tuning, portable kernel.

        int split = 2;
        int block = 128;

        int device = -1;
        hipDeviceProp_t prop = {};

        if (hipGetDevice(&device) == hipSuccess &&
            hipGetDeviceProperties(&prop, device) == hipSuccess) {

            const bool is_gfx1201 =
                std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0 &&
                (prop.gcnArchName[7] == '\0' ||
                 prop.gcnArchName[7] == ':');

            if (is_gfx1201 && prop.warpSize == 32) {

                block = 256;

                if (P.n_seqs == 1) {
                    split = 4;
                } else if (P.n_seqs == 2) {
                    split = 2;
                } else {
                    split = 1;
                }
            }
        }

        // Manual tuning always overrides automatic tuning.
        if (se) {
            split = std::atoi(se);
        }

        if (be) {
            block = std::atoi(be);
        }

        const char * ve =
            std::getenv("OLALA_HIP_M3_VGPR");

        const int mask = ve ? std::atoi(ve) : 0;

        if (mask < 0 || mask > 8) {
            GGML_ABORT("Invalid Mamba VGPR mask");
        }

        if (mask != 0) {
            if (block != 256) {
                GGML_ABORT("Mamba V3 requires block=256");
            }

            bool ok = false;

            switch (split) {
                case 1:
                    ok = m3_launch_decode_vgpr<1>(
                        P, mask, stream);
                    break;
                case 2:
                    ok = m3_launch_decode_vgpr<2>(
                        P, mask, stream);
                    break;
                case 4:
                    ok = m3_launch_decode_vgpr<4>(
                        P, mask, stream);
                    break;
                case 8:
                    ok = m3_launch_decode_vgpr<8>(
                        P, mask, stream);
                    break;
            }

            if (!ok) {
                GGML_ABORT("Invalid Mamba V3 config");
            }

            if (std::getenv("OLALA_HIP_M3_DEBUG")) {
                fprintf(stderr,
                    "[M3 V3] VGPR mask=%d "
                    "block=256 split=%d\n",
                    mask, split);
            }

            return;
        }

        bool launched = false;

        switch (block) {
            case 64:
                launched =
                    m3_launch_decode_hip<64>(
                        P, split, stream);
                break;
            case 128:
                launched =
                    m3_launch_decode_hip<128>(
                        P, split, stream);
                break;
            case 256:
                launched =
                    m3_launch_decode_hip<256>(
                        P, split, stream);
                break;
        }

        if (!launched) {
            GGML_ABORT("Invalid HIP Mamba decode config");
        }

        if (std::getenv("OLALA_HIP_M3_DEBUG")) {
            fprintf(stderr,
                "[M3 V2] NATIVE DECODE "
                "block=%d split=%d heads=%d seqs=%d\n",
                block, split, P.H, P.n_seqs);
        }

        return;
    }

#endif

    if (P.T < 2*M3_CHUNK) {
        P.n_chunks = 1;
        m3_launch<M3_SERIAL>(P, dim3(1, P.H, P.n_seqs), smem_ops, smem_state, in_smem, stream);
        return;
    }

    P.n_chunks = (P.T + M3_CHUNK - 1)/M3_CHUNK;
    const int64_t SD = (int64_t) P.D_qk*P.D_v;
    const size_t angle_count =
        (size_t) n_tok*P.H*P.n_ang;

    size_t rms_count = 0;
    size_t coefs_count = 0;

#if defined(GGML_USE_HIP)

    const char * rms_env =
        std::getenv(
            "OLALA_HIP_M3_PREFILL_RMS"
        );

    const char * vgpr_env =
        std::getenv(
            "OLALA_HIP_M3_PREFILL_VGPR"
        );

    const char * legacy_env =
        std::getenv(
            "OLALA_HIP_M3_PREFILL"
        );

    const bool use_shared_rms =
        rms_env &&
        std::strcmp(rms_env, "1") == 0 &&
        vgpr_env &&
        std::strcmp(vgpr_env, "1") == 0 &&
        (!legacy_env ||
         std::strcmp(legacy_env, "1") != 0) &&
        P.D_qk == 128 &&
        P.D_v == 64 &&
        P.R == 4;

    if (use_shared_rms) {
        rms_count = (size_t) n_tok*2*P.R;
    }

#endif


#if defined(GGML_USE_HIP)

    const char * coefs_env =
        std::getenv(
            "OLALA_HIP_M3_PREFILL_COEFS"
        );

    const char * sync_env =
        std::getenv(
            "OLALA_HIP_M3_PREFILL_SYNC_MASK"
        );

    int coefs_ws = 0;
    int coefs_device = -1;

    if (coefs_env &&
        (std::strcmp(coefs_env, "1") == 0 || std::strcmp(coefs_env, "2") == 0 || (std::strcmp(coefs_env, "3") == 0 || std::strcmp(coefs_env, "4") == 0)) &&
        rms_count != 0 &&
        P.n_ang == 32 &&
        WARP_SIZE == 32 &&
        sync_env &&
        std::strcmp(sync_env, "3") == 0) {

        if (hipGetDevice(&coefs_device) == hipSuccess &&
            hipDeviceGetAttribute(
                &coefs_ws,
                hipDeviceAttributeWarpSize,
                coefs_device
            ) == hipSuccess &&
            coefs_ws == 32) {

            coefs_count =
                (size_t) n_tok*P.H*3;
        }
    }

    if (coefs_env &&
        (std::strcmp(coefs_env, "1") == 0 || std::strcmp(coefs_env, "2") == 0 || (std::strcmp(coefs_env, "3") == 0 || std::strcmp(coefs_env, "4") == 0)) &&
        std::getenv("OLALA_HIP_M3_DEBUG")) {

        fprintf(stderr,
            "[M3 COEFS CHECK] "
            "n_ang=%d WARP_SIZE=%d "
            "physical_wave=%d "
            "rms_count=%zu coefs_count=%zu\n",
            P.n_ang, WARP_SIZE, coefs_ws,
            rms_count, coefs_count);
    }

#endif

    size_t dt_count = 0;

#if defined(GGML_USE_HIP)

    if (coefs_count != 0 &&
        coefs_env &&
        (std::strcmp(coefs_env, "3") == 0 || std::strcmp(coefs_env, "4") == 0)) {

        dt_count = coefs_count / 3;
    }

#endif

    size_t tanh_count = 0;

#if defined(GGML_USE_HIP)

    if (dt_count != 0 &&
        coefs_env &&
        std::strcmp(coefs_env, "4") == 0) {

        tanh_count =
            (size_t) n_tok*P.n_ang;
    }

#endif


    size_t norm_count = 0;

#if defined(GGML_USE_HIP)

    const char * norm_env =
        std::getenv("OLALA_HIP_M3_NORM_MODE");

    const int norm_mode = norm_env
        ? std::atoi(norm_env) : 0;

    GGML_ASSERT(norm_mode >= 0 && norm_mode <= 2);

    const char * fused_norm_env =
        std::getenv("OLALA_HIP_M3_NORM_FUSED");

    const int fused_norm_mode = fused_norm_env
        ? std::atoi(fused_norm_env) : 0;

    GGML_ASSERT(fused_norm_mode >= 0 &&
                fused_norm_mode <= 2);

    const bool fused_norm =
        fused_norm_mode != 0;

    // The existing COEFS=4 path has already
    // checked the device's physical wave size.

    const bool fused_norm_vgpr =
        fused_norm_mode == 2 &&
        WARP_SIZE == 32 &&
        coefs_ws == 32;


    if (norm_mode != 0 &&
        tanh_count != 0 &&
        P.D_qk == 128 &&
        P.D_v == 64 &&
        P.R == 4) {

        norm_count =
            (size_t) n_tok*2*P.R*P.D_qk;

        P.norm_mode = norm_mode;
    }

#endif

    ggml_cuda_pool_alloc<float> angbuf(
        ctx.pool(),
        angle_count + rms_count +
        coefs_count + dt_count + tanh_count + norm_count
    );
    ggml_cuda_pool_alloc<float> wstate(ctx.pool(), (size_t) P.n_chunks*P.n_seqs*P.H*SD);
    ggml_cuda_pool_alloc<float> wdecay(ctx.pool(), (size_t) P.n_chunks*P.n_seqs*P.H);
    P.ang    = angbuf.get();
    P.wstate = wstate.get();
    P.wdecay = wdecay.get();

    P.coefs_precomputed = nullptr;

#if defined(GGML_USE_HIP)

    if (coefs_count != 0) {

        float * coefs_out =
            angbuf.get() +
            angle_count +
            rms_count;

        P.coefs_precomputed = coefs_out;

        if (std::strcmp(coefs_env, "4") == 0) {

            constexpr int COEFS_BLOCK = 128;

            const int64_t count =
                (int64_t) n_tok * P.H;

            const int64_t blocks =
                (count + COEFS_BLOCK - 1)
                / COEFS_BLOCK;

            GGML_ASSERT(dt_count == (size_t) count);
            GGML_ASSERT(rms_count != 0);
            GGML_ASSERT(
                tanh_count ==
                (size_t) n_tok*P.n_ang
            );

            float * dt_out =
                coefs_out + coefs_count;

            float * tanh_out =
                dt_out + dt_count;

            float * rms_out =
                angbuf.get() + angle_count;

            mamba3_mimo_coefs_parallel_dt_hip
                <<<dim3(blocks),
                   COEFS_BLOCK, 0, stream>>>(
                    P, coefs_out, dt_out
                );

            if (fused_norm && norm_count != 0) {

                float * norm_out =
                    angbuf.get() +
                    angle_count +
                    rms_count +
                    coefs_count +
                    dt_count +
                    tanh_count;

                if (fused_norm_vgpr) {

                    if (P.norm_mode == 1) {

                        mamba3_mimo_rms_tanh_normalize_vgpr_hip<1>
                            <<<dim3(n_tok), 256, 0, stream>>>(
                                P, rms_out, tanh_out, norm_out);

                    } else {

                        mamba3_mimo_rms_tanh_normalize_vgpr_hip<2>
                            <<<dim3(n_tok), 256, 0, stream>>>(
                                P, rms_out, tanh_out, norm_out);
                    }

                    if (std::getenv("OLALA_HIP_M3_DEBUG")) {

                        fprintf(stderr,
                            "[M3 PREFILL P10.9.3] "
                            "VGPR_NORM=%d WAVE=32 BLOCK=256\n",
                            P.norm_mode);
                    }

                } else if (P.norm_mode == 1) {

                    mamba3_mimo_rms_tanh_normalize_hip<1>
                        <<<dim3(n_tok), 256, 0, stream>>>(
                            P, rms_out, tanh_out, norm_out);

                } else {

                    mamba3_mimo_rms_tanh_normalize_hip<2>
                        <<<dim3(n_tok), 256, 0, stream>>>(
                            P, rms_out, tanh_out, norm_out);
                }

                if (std::getenv("OLALA_HIP_M3_DEBUG")) {
                    fprintf(stderr,
                        "[M3 PREFILL P10.9.2] "
                        "FUSED_NORM=%d\n",
                        P.norm_mode);
                }

            } else {

                mamba3_mimo_rms_tanh_hip
                    <<<dim3(n_tok), 256, 0, stream>>>(
                        P, rms_out, tanh_out);
            }

            mamba3_mimo_angles_dt_tanh_hip
                <<<dim3(P.H, P.n_seqs),
                   WARP_SIZE, 0, stream>>>(
                    P, dt_out, tanh_out
                );

            if (std::getenv(
                "OLALA_HIP_M3_DEBUG")) {

                fprintf(stderr,
                    "[M3 PREFILL P9.3.6] "
                    "PRE_TANH=1 "
                    "TOKENS=%lld "
                    "TANH_BYTES=%zu\n",
                    (long long) n_tok,
                    tanh_count*sizeof(float));
            }

        } else if (std::strcmp(coefs_env, "3") == 0) {

            constexpr int COEFS_BLOCK = 128;

            const int64_t count =
                (int64_t) n_tok * P.H;

            const int64_t blocks =
                (count + COEFS_BLOCK - 1)
                / COEFS_BLOCK;

            GGML_ASSERT(dt_count == (size_t) count);

            float * dt_out =
                coefs_out + coefs_count;

            mamba3_mimo_coefs_parallel_dt_hip
                <<<dim3(blocks),
                   COEFS_BLOCK, 0, stream>>>(
                    P, coefs_out, dt_out
                );

            mamba3_mimo_angles_dt_hip
                <<<dim3(P.H, P.n_seqs),
                   WARP_SIZE, 0, stream>>>(
                    P, dt_out
                );

            if (std::getenv(
                "OLALA_HIP_M3_DEBUG")) {

                fprintf(stderr,
                    "[M3 PREFILL P9.3.5] "
                    "PRE_DT=1 "
                    "BLOCKS=%lld "
                    "DT_BYTES=%zu\n",
                    (long long) blocks,
                    dt_count*sizeof(float));
            }

        } else if (std::strcmp(coefs_env, "2") == 0) {

            constexpr int COEFS_BLOCK = 128;

            const int64_t count =
                (int64_t) n_tok * P.H;

            const int64_t blocks =
                (count + COEFS_BLOCK - 1)
                / COEFS_BLOCK;

            mamba3_mimo_coefs_parallel_hip
                <<<dim3(blocks),
                   COEFS_BLOCK, 0, stream>>>(
                    P, coefs_out
                );

            // Keep the original angle arithmetic.
            mamba3_mimo_angles_cuda
                <<<dim3(P.H, P.n_seqs),
                   WARP_SIZE, 0, stream>>>(P);

            if (std::getenv(
                "OLALA_HIP_M3_DEBUG")) {

                fprintf(stderr,
                    "[M3 PREFILL P9.3.4] "
                    "PARALLEL_COEFS=1 "
                    "BLOCKS=%lld BLOCK=%d "
                    "BYTES=%zu\n",
                    (long long) blocks,
                    COEFS_BLOCK,
                    coefs_count*sizeof(float));
            }

        } else {

mamba3_mimo_angles_coefs_hip
            <<<dim3(P.H, P.n_seqs),
               32, 0, stream>>>(
                P, coefs_out
            );

        if (std::getenv(
            "OLALA_HIP_M3_DEBUG")) {

            fprintf(stderr,
                "[M3 PREFILL P9.3.3] "
                "FUSED_ANGLES=1 BYTES=%zu\n",
                coefs_count*sizeof(float));
        }

        }

    } else

#endif

    {
        mamba3_mimo_angles_cuda
            <<<dim3(P.H, P.n_seqs),
               WARP_SIZE, 0, stream>>>(P);
    }

    P.rms_precomputed = nullptr;

#if defined(GGML_USE_HIP)

    if (rms_count != 0) {

        float * rms_out =
            angbuf.get() + angle_count;

        P.rms_precomputed = rms_out;

        if (tanh_count == 0) {
            mamba3_mimo_rms_hip
            <<<dim3(n_tok), 256, 0, stream>>>(
                P, rms_out
            );
        } else if (std::getenv("OLALA_HIP_M3_DEBUG")) {
            fprintf(stderr,
                "[M3 PREFILL P9.3.6] RMS_ALREADY_PREPARED=1\n");
        }

        if (std::getenv(
            "OLALA_HIP_M3_DEBUG")) {

            fprintf(stderr,
                "[M3 PREFILL P9.3.1] "
                "RMS=1 TOKENS=%lld BYTES=%zu\n",
                (long long) n_tok,
                rms_count*sizeof(float));
        }
    }

#endif




#if defined(GGML_USE_HIP)

    if (norm_count != 0) {

        GGML_ASSERT(P.rms_precomputed != nullptr);

        float * norm_out =
            angbuf.get() +
            angle_count +
            rms_count +
            coefs_count +
            dt_count +
            tanh_count;

        P.norm_precomputed = norm_out;

        if (!fused_norm) {

            if (P.norm_mode == 1) {

                mamba3_mimo_normalize_hip<1>
                    <<<dim3(n_tok), 256, 0, stream>>>(
                        P, P.rms_precomputed, norm_out);

            } else {

                mamba3_mimo_normalize_hip<2>
                    <<<dim3(n_tok), 256, 0, stream>>>(
                        P, P.rms_precomputed, norm_out);
            }

        }

        if (std::getenv("OLALA_HIP_M3_DEBUG")) {

            fprintf(stderr,
                "[M3 PREFILL P10.9.1] "
                "NORM_PREP=%d BYTES=%zu\n",
                P.norm_mode,
                norm_count*sizeof(float));
        }
    }

#endif

    const dim3 grid_chunks(P.n_chunks, P.H, P.n_seqs);

#if defined(GGML_USE_HIP)
    const char * pe =
        std::getenv("OLALA_HIP_M3_PREFILL");

    bool native_prefill =
        pe && pe[0] == '1' && pe[1] == '\0' &&
        P.D_qk == 128 &&
        P.D_v == 64 &&
        P.R == 4;

    int prefill_split = 2;
    int prefill_block = 256;

    if (native_prefill) {
        const char * se =
            std::getenv("OLALA_HIP_M3_PREFILL_SPLIT");

        const char * be =
            std::getenv("OLALA_HIP_M3_PREFILL_BLOCK");

        if (se) {
            prefill_split = std::atoi(se);
        }

        if (be) {
            prefill_block = std::atoi(be);
        }

        GGML_ASSERT(
            prefill_split == 1 ||
            prefill_split == 2 ||
            prefill_split == 4 ||
            prefill_split == 8
        );

        GGML_ASSERT(
            prefill_block == 128 ||
            prefill_block == 256
        );

        GGML_ASSERT(
            smem_ops + smem_state / prefill_split
                <= smem_max
        );

        if (std::getenv("OLALA_HIP_M3_DEBUG")) {
            fprintf(stderr,
                "[M3 PREFILL P1] T=%d chunks=%d "
                "block=%d split=%d\n",
                P.T, P.n_chunks,
                prefill_block, prefill_split);
        }
    }
#endif


#if defined(GGML_USE_HIP)
    if (native_prefill) {
        m3_launch_prefill_hip<M3_PHASE1>(
            P, prefill_split, prefill_block,
            smem_ops, smem_state, stream
        );
    } else
#endif
    {

#if defined(GGML_USE_HIP)
    if (!m3_try_prefill_vgpr<M3_PHASE1>(
            P, smem_ops, stream))
#endif
    {
        m3_launch<M3_PHASE1>(P, grid_chunks, smem_ops, smem_state, in_smem, stream);
    }

    }
    #if defined(GGML_USE_HIP)
    if (!m3_try_chunk_scan_vgpr(P, stream))
#endif
    {
        if (smem_state <= smem_max) {
        CUDA_SET_SHARED_MEMORY_LIMIT((mamba3_mimo_chunk_scan_cuda<true>), smem_max);
        mamba3_mimo_chunk_scan_cuda<true><<<dim3(P.H, P.n_seqs), M3_NTHREADS, smem_state, stream>>>(P);
    } else {
        mamba3_mimo_chunk_scan_cuda<false><<<dim3(P.H, P.n_seqs), M3_NTHREADS, 0, stream>>>(P);
    }
    }
#if defined(GGML_USE_HIP)
    if (native_prefill) {
        m3_launch_prefill_hip<M3_PHASE3>(
            P, prefill_split, prefill_block,
            smem_ops, smem_state, stream
        );
    } else
#endif
    {

#if defined(GGML_USE_HIP)
    if (!m3_try_prefill_vgpr<M3_PHASE3>(
            P, smem_ops, stream))
#endif
    {
        m3_launch<M3_PHASE3>(P, grid_chunks, smem_ops, smem_state, in_smem, stream);
    }

    }
}

// ---------------------------------------------------------------------------
// geodesic residual: one block per row

static __global__ void geodesic_cuda(
        const float * __restrict__ x, const float * __restrict__ g, float * __restrict__ dst,
        const float * __restrict__ scale, const float * __restrict__ bias, const float inv_depth,
        const int n, const int64_t ne1, const int64_t ne2,
        const int64_t sx1, const int64_t sx2, const int64_t sx3,
        const int64_t sg1, const int64_t sg2, const int64_t sg3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3) {
    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1, i2 = (ir/ne1) % ne2, i3 = ir/(ne1*ne2);
    const float * xr = x   + i1*sx1 + i2*sx2 + i3*sx3;
    const float * gr = g   + i1*sg1 + i2*sg2 + i3*sg3;
    float       * yr = dst + i1*sd1 + i2*sd2 + i3*sd3;

    __shared__ float red[32];
    __shared__ float bc[2];
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE, nw = blockDim.x / WARP_SIZE;

    auto block_sum = [&](float v) -> float {
        v = warp_reduce_sum(v);
        if (lane == 0) red[warp] = v;
        __syncthreads();
        v = lane < nw ? red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        __syncthreads();
        return v;
    };

    float xx = 0.0f, xg = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        xx += xr[i]*xr[i];
        xg += xr[i]*gr[i];
    }
    xx = block_sum(xx);
    xg = block_sum(xg);
    const float x_norm_sq = fmaxf(xx, 1e-12f);
    const float coef      = xg/x_norm_sq;

    float pp = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float gp = gr[i] - coef*xr[i];
        pp += gp*gp;
    }
    pp = block_sum(pp);

    if (tid == 0) {
        const float pi4      = 0.785398163f;
        const float tan_norm = fmaxf(sqrtf(pp), 1e-8f);
        const float xn       = sqrtf(x_norm_sq);
        float theta = fminf(tan_norm/fmaxf(xn, 1e-6f), pi4);
        theta = fminf((theta*scale[0] + bias[0])*inv_depth, pi4);
        bc[0] = cosf(theta);
        bc[1] = sinf(theta)*xn/tan_norm;
    }
    __syncthreads();
    const float c = bc[0], s = bc[1];
    for (int i = tid; i < n; i += blockDim.x) {
        yr[i] = xr[i]*c + (gr[i] - coef*xr[i])*s;
    }
}


#if defined(GGML_USE_HIP)

// OLALA AMD Native V1: paired FP32 reduction.
struct olala_geo_pair {
    float xx;
    float xg;
};

struct olala_geo_pair_add {
    __host__ __device__
    olala_geo_pair operator()(
        const olala_geo_pair &a,
        const olala_geo_pair &b
    ) const {
        return {a.xx + b.xx, a.xg + b.xg};
    }
};

template<unsigned int BLOCK_SIZE>
static __global__ void geodesic_hip_native(
        const float * __restrict__ x, const float * __restrict__ g, float * __restrict__ dst,
        const float * __restrict__ scale, const float * __restrict__ bias, const float inv_depth,
        const int n, const int64_t ne1, const int64_t ne2,
        const int64_t sx1, const int64_t sx2, const int64_t sx3,
        const int64_t sg1, const int64_t sg2, const int64_t sg3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3) {
    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1, i2 = (ir/ne1) % ne2, i3 = ir/(ne1*ne2);
    const float * xr = x   + i1*sx1 + i2*sx2 + i3*sx3;
    const float * gr = g   + i1*sg1 + i2*sg2 + i3*sg3;
    float       * yr = dst + i1*sd1 + i2*sd2 + i3*sd3;

    __shared__ float red[32];
    __shared__ float bc[2];
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE, nw = blockDim.x / WARP_SIZE;

    auto block_sum = [&](float v) -> float {
        v = warp_reduce_sum(v);
        if (lane == 0) red[warp] = v;
        __syncthreads();
        v = lane < nw ? red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        __syncthreads();
        return v;
    };

    float xx = 0.0f, xg = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        xx += xr[i]*xr[i];
        xg += xr[i]*gr[i];
    }
    using pair_reduce_t =
        rocprim::block_reduce<olala_geo_pair, BLOCK_SIZE>;

    __shared__ typename pair_reduce_t::storage_type pair_storage;
    __shared__ olala_geo_pair pair_shared;

    olala_geo_pair pair_input = {xx, xg};
    olala_geo_pair pair_result;

    pair_reduce_t().reduce(
        pair_input,
        pair_result,
        pair_storage,
        olala_geo_pair_add{}
    );

    if (tid == 0) {
        pair_shared = pair_result;
    }

    __syncthreads();

    xx = pair_shared.xx;
    xg = pair_shared.xg;
    const float x_norm_sq = fmaxf(xx, 1e-12f);
    const float coef      = xg/x_norm_sq;

    float pp = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float gp = gr[i] - coef*xr[i];
        pp += gp*gp;
    }
    pp = block_sum(pp);

    if (tid == 0) {
        const float pi4      = 0.785398163f;
        const float tan_norm = fmaxf(sqrtf(pp), 1e-8f);
        const float xn       = sqrtf(x_norm_sq);
        float theta = fminf(tan_norm/fmaxf(xn, 1e-6f), pi4);
        theta = fminf((theta*scale[0] + bias[0])*inv_depth, pi4);
        bc[0] = cosf(theta);
        bc[1] = sinf(theta)*xn/tan_norm;
    }
    __syncthreads();
    const float c = bc[0], s = bc[1];
    for (int i = tid; i < n; i += blockDim.x) {
        yr[i] = xr[i]*c + (gr[i] - coef*xr[i])*s;
    }
}


template<unsigned int BLOCK_SIZE>
static __global__ void geodesic_hip_vgpr(
        const float * __restrict__ x, const float * __restrict__ g, float * __restrict__ dst,
        const float * __restrict__ scale, const float * __restrict__ bias, const float inv_depth,
        const int n, const int64_t ne1, const int64_t ne2,
        const int64_t sx1, const int64_t sx2, const int64_t sx3,
        const int64_t sg1, const int64_t sg2, const int64_t sg3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3) {
    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1, i2 = (ir/ne1) % ne2, i3 = ir/(ne1*ne2);
    const float * xr = x   + i1*sx1 + i2*sx2 + i3*sx3;
    const float * gr = g   + i1*sg1 + i2*sg2 + i3*sg3;
    float       * yr = dst + i1*sd1 + i2*sd2 + i3*sd3;

    __shared__ float red[32];
    __shared__ float bc[2];
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE, nw = blockDim.x / WARP_SIZE;

    auto block_sum = [&](float v) -> float {
        v = warp_reduce_sum(v);
        if (lane == 0) red[warp] = v;
        __syncthreads();
        v = lane < nw ? red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        __syncthreads();
        return v;
    };

    constexpr int N = 1536;
    static_assert(N % BLOCK_SIZE == 0);
    constexpr int ITEMS = N / BLOCK_SIZE;

    float x_reg[ITEMS];
    float g_reg[ITEMS];

    float xx = 0.0f, xg = 0.0f;

    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int i = tid + j * BLOCK_SIZE;

        x_reg[j] = xr[i];
        g_reg[j] = gr[i];

        xx += x_reg[j] * x_reg[j];
        xg += x_reg[j] * g_reg[j];
    }
    using pair_reduce_t =
        rocprim::block_reduce<olala_geo_pair, BLOCK_SIZE>;

    __shared__ typename pair_reduce_t::storage_type pair_storage;
    __shared__ olala_geo_pair pair_shared;

    olala_geo_pair pair_input = {xx, xg};
    olala_geo_pair pair_result;

    pair_reduce_t().reduce(
        pair_input,
        pair_result,
        pair_storage,
        olala_geo_pair_add{}
    );

    if (tid == 0) {
        pair_shared = pair_result;
    }

    __syncthreads();

    xx = pair_shared.xx;
    xg = pair_shared.xg;
    const float x_norm_sq = fmaxf(xx, 1e-12f);
    const float coef      = xg/x_norm_sq;

    float pp = 0.0f;

    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const float gp = g_reg[j] - coef*x_reg[j];

        // Reuse g registers for the orthogonal vector.
        g_reg[j] = gp;
        pp += gp*gp;
    }
    pp = block_sum(pp);

    if (tid == 0) {
        const float pi4      = 0.785398163f;
        const float tan_norm = fmaxf(sqrtf(pp), 1e-8f);
        const float xn       = sqrtf(x_norm_sq);
        float theta = fminf(tan_norm/fmaxf(xn, 1e-6f), pi4);
        theta = fminf((theta*scale[0] + bias[0])*inv_depth, pi4);
        bc[0] = cosf(theta);
        bc[1] = sinf(theta)*xn/tan_norm;
    }
    __syncthreads();
    const float c = bc[0], s = bc[1];
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int i = tid + j * BLOCK_SIZE;
        yr[i] = x_reg[j]*c + g_reg[j]*s;
    }
}

#endif

void ggml_cuda_op_geodesic(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * g = dst->src[1];
    GGML_ASSERT(x->nb[0] == sizeof(float) && g->nb[0] == sizeof(float));
    const int64_t nr = ggml_nrows(x);
    const int n = (int) x->ne[0];
    const int nthreads = n >= 1024 ? 512 : (n >= 256 ? 256 : 128);

#if defined(GGML_USE_HIP)
    const char * native_env = std::getenv("OLALA_HIP_NATIVE_GEO");

    if (native_env && native_env[0] == '1'
                   && native_env[1] == '\0') {

        int hip_threads = nthreads;

        // OLALA AMD Native V2.1
        // Experimental tuning for embedding size 1536.
        if (n == 1536) {
            if (nr <= 64) {
                hip_threads = 512;
            } else if (nr < 256) {
                hip_threads = 256;
            } else {
                hip_threads = 64;
            }
        }


        const char * block_env =
            std::getenv("OLALA_HIP_GEO_BLOCK");

        if (block_env) {
            const int requested = std::atoi(block_env);

            switch (requested) {
                case 32:
                case 64:
                case 128:
                case 256:
                case 512:
                    hip_threads = requested;
                    break;
                default:
                    GGML_ABORT("Invalid HIP Geodesic block size");
            }
        }

        const char * vgpr_env =
            std::getenv("OLALA_HIP_GEO_VGPR");

        const bool use_vgpr =
            n == 1536 &&
            vgpr_env &&
            vgpr_env[0] == '1' &&
            vgpr_env[1] == '\0';

        // OLALA AMD Native V3.1: VGPR tuning.
        if (use_vgpr && !block_env) {
            if (nr <= 64) {
                hip_threads = 128;
            } else if (nr < 256) {
                hip_threads = 32;
            } else {
                hip_threads = 64;
            }
        }

        switch (hip_threads) {
            case 32:
                if (use_vgpr) {
                    geodesic_hip_vgpr<32><<<nr, 32, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) g->data, (float *) dst->data,
                    (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
                    n, x->ne[1], x->ne[2],
                    x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                    g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
                    dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
                } else {
                    geodesic_hip_native<32><<<nr, 32, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) g->data, (float *) dst->data,
                    (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
                    n, x->ne[1], x->ne[2],
                    x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                    g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
                    dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
                }
                return;
            case 64:
                if (use_vgpr) {
                    geodesic_hip_vgpr<64><<<nr, 64, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) g->data, (float *) dst->data,
                    (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
                    n, x->ne[1], x->ne[2],
                    x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                    g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
                    dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
                } else {
                    geodesic_hip_native<64><<<nr, 64, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) g->data, (float *) dst->data,
                    (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
                    n, x->ne[1], x->ne[2],
                    x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                    g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
                    dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
                }
                return;
            case 128:
                if (use_vgpr) {
                    geodesic_hip_vgpr<128><<<nr, 128, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) g->data, (float *) dst->data,
                    (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
                    n, x->ne[1], x->ne[2],
                    x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                    g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
                    dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
                } else {
                    geodesic_hip_native<128><<<nr, 128, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) g->data, (float *) dst->data,
                    (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
                    n, x->ne[1], x->ne[2],
                    x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                    g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
                    dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
                }
                return;
            case 256:
                if (use_vgpr) {
                    geodesic_hip_vgpr<256><<<nr, 256, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) g->data, (float *) dst->data,
                    (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
                    n, x->ne[1], x->ne[2],
                    x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                    g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
                    dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
                } else {
                    geodesic_hip_native<256><<<nr, 256, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) g->data, (float *) dst->data,
                    (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
                    n, x->ne[1], x->ne[2],
                    x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                    g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
                    dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
                }
                return;
            case 512:
                if (use_vgpr) {
                    geodesic_hip_vgpr<512><<<nr, 512, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) g->data, (float *) dst->data,
                    (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
                    n, x->ne[1], x->ne[2],
                    x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                    g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
                    dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
                } else {
                    geodesic_hip_native<512><<<nr, 512, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) g->data, (float *) dst->data,
                    (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
                    n, x->ne[1], x->ne[2],
                    x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                    g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
                    dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
                }
                return;

        }
    }
#endif

    geodesic_cuda<<<nr, nthreads, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) g->data, (float *) dst->data,
        (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, ggml_get_op_params_f32(dst, 0),
        n, x->ne[1], x->ne[2],
        x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
        g->nb[1]/4, g->nb[2]/4, g->nb[3]/4,
        dst->nb[1]/4, dst->nb[2]/4, dst->nb[3]/4);
}
