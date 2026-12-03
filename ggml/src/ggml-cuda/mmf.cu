#include "ggml.h"
#include "mmf.cuh"
#include "mmid.cuh"
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <cstring>

static __forceinline__ int mmf_get_rows_per_block(const int cc) {
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMF_ROWS_PER_BLOCK_CDNA;
    } else {
        return MMF_ROWS_PER_BLOCK;
    }
}


#if defined(GGML_USE_HIP)

static __global__ void mmf_build_tiles_hip(
    const int32_t * __restrict__ bounds,
    int2 * __restrict__ tasks,
    int experts,
    int capacity) {

    constexpr int BLOCK = 256;
    constexpr int TILE = 16;

    __shared__ int scan[BLOCK];

    const int tid = threadIdx.x;

    int tiles = 0;

    if (tid < experts) {

        const int count =
            bounds[tid+1] - bounds[tid];

        tiles = (count+TILE-1)/TILE;
    }

    scan[tid] = tiles;

    __syncthreads();

    for (int step = 1;
         step < BLOCK;
         step <<= 1) {

        int v = 0;

        if (tid >= step) {
            v = scan[tid-step];
        }

        __syncthreads();

        scan[tid] += v;

        __syncthreads();
    }

    const int total = scan[BLOCK-1];

    // Capacity follows:
    // sum ceil(n_e/16)
    // <= floor((sum n_e + 15*experts)/16).

    if (tid == 0) {

        tasks[0] = make_int2(total,0);
    }

    const int start = scan[tid]-tiles;

    if (tid < experts) {

        for (int j = 0; j < tiles; ++j) {

            const int pos = start+j;

            if (pos < capacity) {

                tasks[pos+1] =
                    make_int2(tid,j);
            }
        }
    }
}

#endif


#if defined(GGML_USE_HIP)


#endif


#if defined(GGML_USE_HIP)

template<int GROUP>
static __global__ void mmf_prepare_experts_hip_stage1(
    const int32_t * __restrict__ ids,
    uint32_t * __restrict__ bitmap,
    int32_t * __restrict__ counts,
    int tokens,
    int si1) {

    constexpr int E = 256;
    constexpr int WORDS = 16;
    constexpr int USED = 6;
    constexpr int BLOCK = 256;

    static_assert(E % GROUP == 0);

    __shared__ uint32_t bits[WORDS][GROUP+1];

    const int tid = threadIdx.x;
    const int first = blockIdx.x*GROUP;

    for (int i = tid;
         i < WORDS*(GROUP+1);
         i += BLOCK) {

        bits[i/(GROUP+1)][i%(GROUP+1)] = 0;
    }

    __syncthreads();

    for (int i = tid;
         i < tokens*USED;
         i += BLOCK) {

        const int token = i/USED;
        const int slot = i%USED;

        const int expert =
            ids[token*si1+slot]-first;

        if (expert >= 0 && expert < GROUP) {

            atomicOr(
                &bits[token/32][expert],
                uint32_t(1) << (token%32));
        }
    }

    __syncthreads();

    for (int i = tid;
         i < GROUP*WORDS;
         i += BLOCK) {

        const int expert = i/WORDS;
        const int word = i%WORDS;

        bitmap[
            (first+expert)*WORDS+word
        ] = bits[word][expert];
    }

    if (tid < GROUP) {

        int count = 0;

#pragma unroll
        for (int w = 0; w < WORDS; ++w) {

            count += __popc(bits[w][tid]);
        }

        counts[first+tid] = count;
    }
}

static __global__ void mmf_prepare_experts_hip_stage2(
    const int32_t * __restrict__ ids,
    const uint32_t * __restrict__ bitmap,
    const int32_t * __restrict__ counts,
    int32_t * __restrict__ src,
    int32_t * __restrict__ dst,
    int32_t * __restrict__ bounds,
    int2 * __restrict__ tasks,
    int tokens,
    int channels,
    int si1,
    int sis1,
    int capacity) {

    constexpr int E = 256;
    constexpr int USED = 6;
    constexpr int WORDS = 16;

    __shared__ int prefix_count[E];
    __shared__ int prefix_tiles[E];

    const int tid = threadIdx.x;
    const int expert = blockIdx.x;

    const int count = counts[tid];

    prefix_count[tid] =
        tid < expert ? count : 0;

    prefix_tiles[tid] =
        tid < expert ? (count+15)/16 : 0;

    __syncthreads();

    // Reduce preceding expert counts.

    for (int step = E/2;
         step > 0;
         step >>= 1) {

        if (tid < step) {

            prefix_count[tid] +=
                prefix_count[tid+step];

            prefix_tiles[tid] +=
                prefix_tiles[tid+step];
        }

        __syncthreads();
    }

    const int start = prefix_count[0];
    const int tile_start = prefix_tiles[0];

    const int expert_count =
        counts[expert];

    const int tile_count =
        (expert_count+15)/16;

    if (tid == 0) {

        bounds[expert] = start;

        if (expert == E-1) {

            bounds[E] = start+expert_count;

            tasks[0] = make_int2(
                tile_start+tile_count,0);
        }
    }

    // Write expert-major tile descriptors.

    for (int j = tid;
         j < tile_count;
         j += E) {

        const int pos = tile_start+j;

        if (pos < capacity) {

            tasks[pos+1] =
                make_int2(expert,j);
        }
    }

    // One thread handles one 32-token word.
    // Words are independently compacted into
    // disjoint ranges using the bitset prefix.

    if (tid < WORDS) {

        const uint32_t * words =
            bitmap+expert*WORDS;

        int out = start;

        for (int w = 0; w < tid; ++w) {

            out += __popc(words[w]);
        }

        uint32_t mask = words[tid];

        while (mask != 0) {

            const int lane =
                __ffs(mask)-1;

            mask &= mask-1;

            const int token =
                tid*32+lane;

            int slot = -1;

#pragma unroll
            for (int j = 0;
                 j < USED; ++j) {

                if (ids[token*si1+j]
                    == expert) {

                    slot = j;
                }
            }

            if (token < tokens &&
                slot >= 0) {

                src[out] =
                    token*sis1
                    + slot%channels;

                dst[out] =
                    token*USED+slot;

                ++out;
            }
        }
    }
}

template<int BLOCK>
static __global__ void mmf_prepare_experts_hip_stage2_small(
    const int32_t * __restrict__ ids,
    const uint32_t * __restrict__ bitmap,
    const int32_t * __restrict__ counts,
    int32_t * __restrict__ src,
    int32_t * __restrict__ dst,
    int32_t * __restrict__ bounds,
    int2 * __restrict__ tasks,
    int tokens,
    int channels,
    int si1,
    int sis1,
    int capacity) {

    constexpr int E = 256;
    constexpr int USED = 6;
    constexpr int WORDS = 16;

    static_assert(BLOCK == 32 || BLOCK == 64 || BLOCK == 128);
    __shared__ int prefix_count[BLOCK];
    __shared__ int prefix_tiles[BLOCK];

    const int tid = threadIdx.x;
    const int expert = blockIdx.x;

    int local_count = 0;
    int local_tiles = 0;

#pragma unroll
    for (int i = tid; i < E; i += BLOCK) {

        if (i < expert) {

            const int count = counts[i];

            local_count += count;
            local_tiles += (count+15)/16;
        }
    }

    prefix_count[tid] = local_count;
    prefix_tiles[tid] = local_tiles;

    __syncthreads();

    // Reduce preceding expert counts.

    for (int step = BLOCK/2;
         step > 0;
         step >>= 1) {

        if (tid < step) {

            prefix_count[tid] +=
                prefix_count[tid+step];

            prefix_tiles[tid] +=
                prefix_tiles[tid+step];
        }

        __syncthreads();
    }

    const int start = prefix_count[0];
    const int tile_start = prefix_tiles[0];

    const int expert_count =
        counts[expert];

    const int tile_count =
        (expert_count+15)/16;

    if (tid == 0) {

        bounds[expert] = start;

        if (expert == E-1) {

            bounds[E] = start+expert_count;

            tasks[0] = make_int2(
                tile_start+tile_count,0);
        }
    }

    // Write expert-major tile descriptors.

    for (int j = tid;
         j < tile_count;
         j += BLOCK) {

        const int pos = tile_start+j;

        if (pos < capacity) {

            tasks[pos+1] =
                make_int2(expert,j);
        }
    }

    // One thread handles one 32-token word.
    // Words are independently compacted into
    // disjoint ranges using the bitset prefix.

    if (tid < WORDS) {

        const uint32_t * words =
            bitmap+expert*WORDS;

        int out = start;

        for (int w = 0; w < tid; ++w) {

            out += __popc(words[w]);
        }

        uint32_t mask = words[tid];

        while (mask != 0) {

            const int lane =
                __ffs(mask)-1;

            mask &= mask-1;

            const int token =
                tid*32+lane;

            int slot = -1;

#pragma unroll
            for (int j = 0;
                 j < USED; ++j) {

                if (ids[token*si1+j]
                    == expert) {

                    slot = j;
                }
            }

            if (token < tokens &&
                slot >= 0) {

                src[out] =
                    token*sis1
                    + slot%channels;

                dst[out] =
                    token*USED+slot;

                ++out;
            }
        }
    }
}

static void mmf_launch_parallel_prep(
    ggml_backend_cuda_context & ctx,
    const int32_t * ids,
    int32_t * src,
    int32_t * dst,
    int32_t * bounds,
    int2 * tasks,
    int tokens,
    int channels,
    int si1,
    int sis1,
    int capacity) {

    constexpr int E = 256;
    constexpr int WORDS = 16;

    ggml_cuda_pool_alloc<uint32_t> bitmap;
    ggml_cuda_pool_alloc<int32_t> counts;

    bitmap.alloc(ctx.pool(),E*WORDS);
    counts.alloc(ctx.pool(),E);

    const char * env =
        std::getenv(
            "OLALA_HIP_MMF_PREP_GROUP");

    const int group =
        env ? std::atoi(env) : 16;

    switch (group) {

        case 8:

            mmf_prepare_experts_hip_stage1<8>
                <<<E/8,256,0,ctx.stream()>>>(
                    ids,bitmap.get(),
                    counts.get(),tokens,si1);

            break;

        case 16:

            mmf_prepare_experts_hip_stage1<16>
                <<<E/16,256,0,ctx.stream()>>>(
                    ids,bitmap.get(),
                    counts.get(),tokens,si1);

            break;

        case 32:

            mmf_prepare_experts_hip_stage1<32>
                <<<E/32,256,0,ctx.stream()>>>(
                    ids,bitmap.get(),
                    counts.get(),tokens,si1);

            break;

        default:

            GGML_ABORT("Invalid P1342 group");
    }

    CUDA_CHECK(cudaGetLastError());

    const char * block_env =
        std::getenv(
            "OLALA_HIP_MMF_PREP_BLOCK");

    const int block =
        block_env ? std::atoi(block_env) : 256;

    switch (block) {

        case 32:

            mmf_prepare_experts_hip_stage2_small<32>
                <<<E,32,0,ctx.stream()>>>(
                    ids,bitmap.get(),counts.get(),
                    src,dst,bounds,tasks,
                    tokens,channels,si1,sis1,
                    capacity);

            break;

        case 64:

            mmf_prepare_experts_hip_stage2_small<64>
                <<<E,64,0,ctx.stream()>>>(
                    ids,bitmap.get(),counts.get(),
                    src,dst,bounds,tasks,
                    tokens,channels,si1,sis1,
                    capacity);

            break;

        case 128:

            mmf_prepare_experts_hip_stage2_small<128>
                <<<E,128,0,ctx.stream()>>>(
                    ids,bitmap.get(),counts.get(),
                    src,dst,bounds,tasks,
                    tokens,channels,si1,sis1,
                    capacity);

            break;

        case 256:

            mmf_prepare_experts_hip_stage2
                <<<E,E,0,ctx.stream()>>>(
                    ids,bitmap.get(),counts.get(),
                    src,dst,bounds,tasks,
                    tokens,channels,si1,sis1,
                    capacity);

            break;

        default:

            GGML_ABORT("Invalid P1343 block");
    }

    if (std::getenv(
            "OLALA_HIP_MMF_DEBUG")) {

        fprintf(stderr,
            "[P1343] PREP_BLOCK=%d\n",
            block);
    }

    CUDA_CHECK(cudaGetLastError());
}

#endif

void ggml_cuda_mul_mat_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);


    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t ids_s0 = ids ? ids->nb[0] / ggml_type_size(ids->type) : 0;
    const int64_t ids_s1 = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mmf_ids_data ids_info{};
    mmf_ids_data * ids_info_ptr = nullptr;
    ggml_cuda_pool_alloc<int32_t> ids_src_compact_dev;
    ggml_cuda_pool_alloc<int32_t> ids_dst_compact_dev;
    ggml_cuda_pool_alloc<int32_t> expert_bounds_dev;
#if defined(GGML_USE_HIP)
    ggml_cuda_pool_alloc<int2> tile_list_dev;
#endif

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_dst      = ids ? ne1 : ne2;

    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1 : s2;

    int64_t stride_channel_y         = ids ? s11  : s12;
    int64_t nchannels_y              = ids ? ne11 : ne12;

    //mul_mat_id: handle broadcast
    if (ids && nchannels_y == 1) {
        stride_channel_y = 0;
        nchannels_y      = ids->ne[0];
    }

    if (ids && ncols_dst > 16) {
        const int64_t n_expert_used = ids->ne[0];
        const int64_t n_experts     = ne02;
        const int64_t n_tokens      = ne12;
        const int64_t ne_get_rows   = n_tokens * n_expert_used;

        ids_src_compact_dev.alloc(ctx.pool(), ne_get_rows);
        ids_dst_compact_dev.alloc(ctx.pool(), ne_get_rows);
        expert_bounds_dev.alloc(ctx.pool(), n_experts + 1);

        const int si1  = static_cast<int>(ids_s1);
        const int sis1 = static_cast<int>(src1->nb[2] / src1->nb[1]);

        GGML_ASSERT(sis1 > 0);


#if defined(GGML_USE_HIP)

        const char * fused_env =
            std::getenv(
                "OLALA_HIP_MMF_FUSED_PREP");

        const char * compact_env =
            std::getenv(
                "OLALA_HIP_MMF_COMPACT_GRID");

        const bool fused =
            fused_env &&
            std::strcmp(fused_env,"1") == 0 &&
            compact_env &&
            std::strcmp(compact_env,"1") == 0 &&
            src0->type == GGML_TYPE_BF16 &&
            n_experts == 256 &&
            n_expert_used == 6 &&
            n_tokens > 16 &&
            n_tokens <= 512 &&
            ne11 > 0 &&
            ne03 == 1 &&
            ne13 == 1 &&
            ((ne00 == 384 && ne01 == 768) ||
             (ne00 == 768 && ne01 == 384));

        const bool audit_fused =
            fused &&
            std::getenv(
                "OLALA_HIP_MMF_PREP_AUDIT");

        if (fused && !audit_fused) {

            const int capacity =
                int((ne_get_rows
                    +15*n_experts)/16);

            tile_list_dev.alloc(
                ctx.pool(),capacity+1);

            mmf_launch_parallel_prep(
                    ctx,
                    ids_d,
                    ids_src_compact_dev.get(),
                    ids_dst_compact_dev.get(),
                    expert_bounds_dev.get(),
                    tile_list_dev.get(),
                    int(n_tokens),
                    int(ne11),
                    si1,
                    sis1,
                    capacity);

            CUDA_CHECK(cudaGetLastError());

            if (std::getenv(
                    "OLALA_HIP_MMF_DEBUG")) {

                fprintf(stderr,
                    "[P1342] FUSED_PREP=1 "
                    "N=%lld ENTRIES=%lld\n",
                    (long long)n_tokens,
                    (long long)ne_get_rows);
            }

        } else
#endif
        {
        ggml_cuda_launch_mm_ids_helper(ids_d, ids_src_compact_dev.get(), ids_dst_compact_dev.get(), expert_bounds_dev.get(),
            static_cast<int>(n_experts), static_cast<int>(n_tokens), static_cast<int>(n_expert_used), static_cast<int>(ne11), si1, sis1, /*write_inverse =*/ false, ctx.stream());
        CUDA_CHECK(cudaGetLastError());
        }


        ids_info.ids_src_compact   = ids_src_compact_dev.get();
        ids_info.ids_dst_compact   = ids_dst_compact_dev.get();
        ids_info.expert_bounds_dev = expert_bounds_dev.get();
        ids_info.n_experts         = static_cast<int>(n_experts);
        ids_info.sis1              = sis1;
        ids_info_ptr = &ids_info;

#if defined(GGML_USE_HIP)

        const char * grid_env =
            std::getenv(
                "OLALA_HIP_MMF_COMPACT_GRID");

        const bool compact =
            grid_env &&
            grid_env[0] == '1' &&
            grid_env[1] == '\0';

        // Generic BF16 indexed path.
        // Limited to one sample and <=256 experts
        // during initial validation.

        if (compact &&
            src0->type == GGML_TYPE_BF16 &&
            n_experts > 0 &&
            n_experts <= 256 &&
            n_tokens > 16 &&
            ne03 == 1 && ne13 == 1) {

            const int64_t capacity =
                (ne_get_rows+15*n_experts)/16;

            GGML_ASSERT(capacity > 0);
            GGML_ASSERT(capacity <= 65535);


            if (!fused || audit_fused) {

                tile_list_dev.alloc(
                    ctx.pool(),capacity+1);

                mmf_build_tiles_hip
                    <<<1,256,0,ctx.stream()>>>(
                        expert_bounds_dev.get(),
                        tile_list_dev.get(),
                        int(n_experts),
                        int(capacity));

                CUDA_CHECK(cudaGetLastError());
            }



            if (audit_fused) {

                const size_t entries =
                    size_t(ne_get_rows);

                std::vector<int32_t>
                    ref_src(entries),
                    ref_dst(entries),
                    ref_bounds(n_experts+1);

                std::vector<int2>
                    ref_tasks(capacity+1);

                CUDA_CHECK(cudaMemcpyAsync(
                    ref_src.data(),
                    ids_src_compact_dev.get(),
                    entries*sizeof(int32_t),
                    cudaMemcpyDeviceToHost,
                    ctx.stream()));

                CUDA_CHECK(cudaMemcpyAsync(
                    ref_dst.data(),
                    ids_dst_compact_dev.get(),
                    entries*sizeof(int32_t),
                    cudaMemcpyDeviceToHost,
                    ctx.stream()));

                CUDA_CHECK(cudaMemcpyAsync(
                    ref_bounds.data(),
                    expert_bounds_dev.get(),
                    (n_experts+1)*sizeof(int32_t),
                    cudaMemcpyDeviceToHost,
                    ctx.stream()));

                CUDA_CHECK(cudaMemcpyAsync(
                    ref_tasks.data(),
                    tile_list_dev.get(),
                    (capacity+1)*sizeof(int2),
                    cudaMemcpyDeviceToHost,
                    ctx.stream()));

                CUDA_CHECK(
                    cudaStreamSynchronize(
                        ctx.stream()));

                // Poison output buffers so missing
                // writes cannot pass the comparison.

                CUDA_CHECK(cudaMemsetAsync(
                    ids_src_compact_dev.get(),
                    0xff,
                    entries*sizeof(int32_t),
                    ctx.stream()));

                CUDA_CHECK(cudaMemsetAsync(
                    ids_dst_compact_dev.get(),
                    0xff,
                    entries*sizeof(int32_t),
                    ctx.stream()));

                CUDA_CHECK(cudaMemsetAsync(
                    expert_bounds_dev.get(),
                    0xff,
                    (n_experts+1)*sizeof(int32_t),
                    ctx.stream()));

                CUDA_CHECK(cudaMemsetAsync(
                    tile_list_dev.get(),
                    0xff,
                    (capacity+1)*sizeof(int2),
                    ctx.stream()));

                mmf_launch_parallel_prep(
                    ctx,
                        ids_d,
                        ids_src_compact_dev.get(),
                        ids_dst_compact_dev.get(),
                        expert_bounds_dev.get(),
                        tile_list_dev.get(),
                        int(n_tokens),
                        int(ne11),
                        si1,
                        sis1,
                        int(capacity));

                CUDA_CHECK(cudaGetLastError());

                std::vector<int32_t>
                    got_src(entries),
                    got_dst(entries),
                    got_bounds(n_experts+1);

                std::vector<int2>
                    got_tasks(capacity+1);

                CUDA_CHECK(cudaMemcpyAsync(
                    got_src.data(),
                    ids_src_compact_dev.get(),
                    entries*sizeof(int32_t),
                    cudaMemcpyDeviceToHost,
                    ctx.stream()));

                CUDA_CHECK(cudaMemcpyAsync(
                    got_dst.data(),
                    ids_dst_compact_dev.get(),
                    entries*sizeof(int32_t),
                    cudaMemcpyDeviceToHost,
                    ctx.stream()));

                CUDA_CHECK(cudaMemcpyAsync(
                    got_bounds.data(),
                    expert_bounds_dev.get(),
                    (n_experts+1)*sizeof(int32_t),
                    cudaMemcpyDeviceToHost,
                    ctx.stream()));

                CUDA_CHECK(cudaMemcpyAsync(
                    got_tasks.data(),
                    tile_list_dev.get(),
                    (capacity+1)*sizeof(int2),
                    cudaMemcpyDeviceToHost,
                    ctx.stream()));

                CUDA_CHECK(
                    cudaStreamSynchronize(
                        ctx.stream()));

                size_t src_diff = 0;
                size_t dst_diff = 0;
                size_t bounds_diff = 0;
                size_t tasks_diff = 0;

                for (size_t i = 0;
                     i < entries; ++i) {

                    src_diff +=
                        ref_src[i] != got_src[i];

                    dst_diff +=
                        ref_dst[i] != got_dst[i];
                }

                for (size_t i = 0;
                     i < ref_bounds.size();
                     ++i) {

                    bounds_diff +=
                        ref_bounds[i]
                        != got_bounds[i];
                }

                const int ref_count =
                    ref_tasks[0].x;

                GGML_ASSERT(ref_count >= 0);
                GGML_ASSERT(ref_count <= capacity);

                GGML_ASSERT(
                    got_tasks[0].x == ref_count);

                for (int i = 0;
                     i <= ref_count; ++i) {

                    tasks_diff +=
                        ref_tasks[i].x
                            != got_tasks[i].x ||
                        ref_tasks[i].y
                            != got_tasks[i].y;
                }

                fprintf(stderr,
                    "[P1342 AUDIT] "
                    "N=%lld ENTRIES=%zu "
                    "TILES=%d "
                    "SRC_DIFF=%zu "
                    "DST_DIFF=%zu "
                    "BOUNDS_DIFF=%zu "
                    "TASKS_DIFF=%zu\n",
                    (long long)n_tokens,
                    entries,
                    ref_count,
                    src_diff,
                    dst_diff,
                    bounds_diff,
                    tasks_diff);

                GGML_ASSERT(src_diff == 0);
                GGML_ASSERT(dst_diff == 0);
                GGML_ASSERT(bounds_diff == 0);
                GGML_ASSERT(tasks_diff == 0);
            }

            ids_info.tile_list =
                tile_list_dev.get();

            ids_info.tile_capacity =
                int(capacity);

            if (std::getenv(
                    "OLALA_HIP_MMF_DEBUG")) {

                const int64_t old_tiles =
                    n_experts*
                    ((n_tokens+15)/16);

                fprintf(stderr,
                    "[P1331] GRID=1 "
                    "K=%lld M=%lld N=%lld "
                    "EXPERTS=%lld USED=%lld "
                    "OLD_TILES=%lld "
                    "CAPACITY=%lld\n",
                    (long long)ne00,
                    (long long)ne01,
                    (long long)n_tokens,
                    (long long)n_experts,
                    (long long)n_expert_used,
                    (long long)old_tiles,
                    (long long)capacity);
            }
        }

#endif

    }

    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int rows_per_block = mmf_get_rows_per_block(cc);

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            constexpr int vals_per_T = 1;
            mul_mat_f_switch_rows_per_block<float>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ids_s0, ids_s1, ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        case GGML_TYPE_F16: {
            const half2 * src0_d = (const half2 *) src0->data;
            constexpr int vals_per_T = 2;
            mul_mat_f_switch_rows_per_block<half2>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ids_s0, ids_s1, ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat162 * src0_d = (const nv_bfloat162 *) src0->data;
            constexpr int vals_per_T = 2;
            mul_mat_f_switch_rows_per_block<nv_bfloat162>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ids_s0, ids_s1, ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

bool ggml_cuda_should_use_mmf(enum ggml_type type, int cc, int warp_size, const int64_t * src0_ne,
        const size_t * src0_nb, const int src1_ncols, bool mul_mat_id) {
    if (ggml_is_quantized(type)) {
        return false;
    }

    const size_t ts = ggml_type_size(type);
    if (src0_ne[0] % (warp_size * (4/ts)) != 0) {
        return false;
    }

    if (src0_nb[0] != ts) {
        return false;
    }

    // Pointers not aligned to the size of half2/nv_bfloat162/float2 would result in a crash:
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src0_nb[i] % (2*ts) != 0) {
            return false;
        }
    }
    if (src0_ne[1] % mmf_get_rows_per_block(cc) != 0) {
        return false;
    }

    if (GGML_CUDA_CC_IS_CDNA3(cc) && type == GGML_TYPE_BF16) {
        return false;
    }

    if (mul_mat_id) {
        if (src0_ne[1] <= 1024 && src1_ncols > 512) {
            return false;
        } else if(src0_ne[1] > 1024 && src1_ncols > 128) {
            return false;
        }
    } else {
        if (GGML_CUDA_CC_IS_RDNA3_0(cc) && src1_ncols > 8) {
            return false;
        } else if (GGML_CUDA_CC_IS_CDNA2(cc) && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
            //TODO: truse CDNA2 as CDNA1, tune the perf when CDNA2 is available.
            return false;
        } else if (GGML_CUDA_CC_IS_CDNA1(cc) && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
            return false;
        } else if (src1_ncols > 16) {
            return false;
        }
    }

    switch (type) {
        case GGML_TYPE_F32:
            return ampere_mma_available(cc) || amd_mfma_available(cc);
        case GGML_TYPE_F16:
            return volta_mma_available(cc) || turing_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc);
        case GGML_TYPE_BF16:
            return ampere_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc);
        default:
            return false;
    }
}
