#include "common.cuh"
#include "ggml.h"
#include "softmax.cuh"

#ifdef GGML_USE_HIP
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#endif // GGML_USE_HIP

#include <algorithm>
#include <cstdint>
#include <utility>

template <typename T>
static __device__ __forceinline__ float t2f32(T val) {
    return (float) val;
}

template <>
__device__ float __forceinline__ t2f32<half>(half val) {
    return __half2float(val);
}

struct soft_max_params {

    int64_t nheads;
    uint32_t n_head_log2;
    int64_t ncols;
    int64_t nrows_x;
    int64_t nrows_y;
    int64_t ne00;
    int64_t ne01;
    int64_t ne02;
    int64_t ne03;
    int64_t nb11;
    int64_t nb12;
    int64_t nb13;

    int64_t ne12;
    int64_t ne13;
    float scale;
    float max_bias;
    float m0;
    float m1;
};

// When ncols_template == 0 the bounds for the loops in this function are not known and can't be unrolled.
// As we want to keep pragma unroll for all other cases we suppress the clang transformation warning here.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif // __clang__
template <bool use_shared, int ncols_template, int block_size_template, typename T>
static __global__ void soft_max_f32(
        const float * x, const T * mask, const float * sinks, float * dst, const soft_max_params p) {
    const int ncols = ncols_template == 0 ? p.ncols : ncols_template;

    const int tid  = threadIdx.x;

    const int64_t i03 = blockIdx.z;
    const int64_t i02 = blockIdx.y;
    const int64_t i01 = blockIdx.x;

    //TODO: noncontigous inputs/outputs
    const int rowx = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;

    const int64_t i11 = i01;
    const int64_t i12 = i02 % p.ne12;
    const int64_t i13 = i03 % p.ne13;

    x    += int64_t(rowx)*ncols;
    mask += (i11*p.nb11 + i12*p.nb12 + i13*p.nb13) / sizeof(T) * (mask != nullptr);
    dst  += int64_t(rowx)*ncols;

    const int block_size = block_size_template == 0 ? blockDim.x : block_size_template;

    const float slope = get_alibi_slope(p.max_bias, i02, p.n_head_log2, p.m0, p.m1);

    extern __shared__ float data_soft_max_f32[];
    float * buf_iw = data_soft_max_f32; // shared memory buffer for inter-warp communication
    // shared memory buffer to cache values between iterations:
    float * vals = use_shared ? buf_iw + WARP_SIZE : dst;

    float max_val = sinks ? sinks[i02] : -INFINITY;

#pragma unroll
    for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;

        if (ncols_template == 0 && col >= ncols) {
            break;
        }

        const float val = x[col]*p.scale + (mask ? slope*t2f32(mask[col]) : 0.0f);

        vals[col] = val;
        max_val = max(max_val, val);
    }

    // find the max value in the block
    max_val = block_reduce<block_reduce_method::MAX, block_size_template>(max_val, buf_iw);

    float tmp = 0.0f; // partial sum

#pragma unroll
    for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;

        if (ncols_template == 0 && col >= ncols) {
            break;
        }

        const float val = expf(vals[col] - max_val);
        tmp += val;
        vals[col] = val;
    }

    if (block_size > WARP_SIZE) {
        // sync is needed as we reuse buf_iw across block_reduce invocations, see #26385
        // for block_size <= WARP_SIZE, block_reduce does not access buf_iw
        __syncthreads();
    }
    // find the sum of exps in the block
    tmp = block_reduce<block_reduce_method::SUM, block_size_template>(tmp, buf_iw);

    if (sinks) {
        tmp += expf(sinks[i02] - max_val);
    }

    const float inv_sum = 1.0f / tmp;

#pragma unroll
    for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;

        if (ncols_template == 0 && col >= ncols) {
            return;
        }

        dst[col] = vals[col] * inv_sum;
    }
}

#define CUDA_SOFT_MAX_SHORT_NCOLS 8

template <typename T>
static __global__ void soft_max_f32_short(
        const float * x, const T * mask, const float * sinks, float * dst, const soft_max_params p,
        const uint3 ne01_fdv, const uint3 ne02_fdv, const uint3 ne12_fdv, const uint3 ne13_fdv) {
    const uint32_t rowx = blockIdx.x*blockDim.x + threadIdx.x;
    if (rowx >= p.nrows_x) {
        return;
    }

    const uint32_t i012 = fastdiv(rowx, ne01_fdv);
    const uint32_t i01  = rowx - i012*ne01_fdv.z;
    const uint32_t i03  = fastdiv(i012, ne02_fdv);
    const uint32_t i02  = i012 - i03*ne02_fdv.z;

    const uint32_t i12 = fastmodulo(i02, ne12_fdv);
    const uint32_t i13 = fastmodulo(i03, ne13_fdv);

    const int ncols = p.ncols;

    x    += (int64_t) rowx*ncols;
    mask += (i01*p.nb11 + i12*p.nb12 + i13*p.nb13) / sizeof(T) * (mask != nullptr);
    dst  += (int64_t) rowx*ncols;

    const float slope = get_alibi_slope(p.max_bias, i02, p.n_head_log2, p.m0, p.m1);

    float vals[CUDA_SOFT_MAX_SHORT_NCOLS];
    float max_val = sinks ? sinks[i02] : -INFINITY;

#pragma unroll
    for (int col = 0; col < CUDA_SOFT_MAX_SHORT_NCOLS; ++col) {
        if (col < ncols) {
            vals[col] = x[col]*p.scale + (mask ? slope*t2f32(mask[col]) : 0.0f);
            max_val = max(max_val, vals[col]);
        }
    }

    float sum = sinks ? expf(sinks[i02] - max_val) : 0.0f;

#pragma unroll
    for (int col = 0; col < CUDA_SOFT_MAX_SHORT_NCOLS; ++col) {
        if (col < ncols) {
            vals[col] = expf(vals[col] - max_val);
            sum += vals[col];
        }
    }

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int col = 0; col < CUDA_SOFT_MAX_SHORT_NCOLS; ++col) {
        if (col < ncols) {
            dst[col] = vals[col]*inv_sum;
        }
    }
}

template <int n_elem_per_thread = 0>
static __device__ void soft_max_f32_parallelize_cols_single_row(const float * __restrict__ x,
                                                                float * __restrict__ dst,
                                                                float * __restrict__ tmp_maxs,
                                                                float * __restrict__ tmp_sums,
                                                                float * shared_vals_max,
                                                                float * shared_vals_sum,
                                                                const soft_max_params p) {
    namespace cg = cooperative_groups;

    const cg::grid_group g = cg::this_grid();

    const int tid       = threadIdx.x;
    const int col_start = blockIdx.x * blockDim.x + tid;
    const int step_size = gridDim.x * blockDim.x;

    if constexpr (n_elem_per_thread > 0) {
        float local_vals[n_elem_per_thread];
        float local_max = -INFINITY;

#pragma unroll
        for (int i = 0; i < n_elem_per_thread; i++) {
            const int idx = col_start + i * step_size;
            local_vals[i] = idx < p.ncols ? x[idx] : -INFINITY;
            local_max     = fmaxf(local_max, local_vals[i]);
        }

        local_max = block_reduce<block_reduce_method::MAX>(local_max, shared_vals_max);

        if (tid == 0) {
            tmp_maxs[blockIdx.x] = local_max;
        }
        g.sync();

        local_max = -INFINITY;
        for (int i = tid; i < (int) gridDim.x; i += blockDim.x) {
            local_max = fmaxf(local_max, tmp_maxs[i]);
        }
        local_max = block_reduce<block_reduce_method::MAX>(local_max, shared_vals_max);

        float tmp_expf = 0.0f;
#pragma unroll
        for (int i = 0; i < n_elem_per_thread; i++) {
            const int idx = col_start + i * step_size;
            if (idx < p.ncols) {
                const float tmp = expf(local_vals[i] - local_max);
                local_vals[i]   = tmp;
                tmp_expf       += tmp;
            }
        }

        tmp_expf = block_reduce<block_reduce_method::SUM>(tmp_expf, shared_vals_sum);

        if (tid == 0) {
            tmp_sums[blockIdx.x] = tmp_expf;
        }
        g.sync();

        tmp_expf = 0.0f;
        for (int i = tid; i < (int) gridDim.x; i += blockDim.x) {
            tmp_expf += tmp_sums[i];
        }
        tmp_expf = block_reduce<block_reduce_method::SUM>(tmp_expf, shared_vals_sum);

        const float inv_sum = 1.0f / tmp_expf;

#pragma unroll
        for (int i = 0; i < n_elem_per_thread; i++) {
            const int idx = col_start + i * step_size;
            if (idx < p.ncols) {
                dst[idx] = local_vals[i] * inv_sum;
            }
        }
    } else {
        const int n_elem = 4;
        float local_vals[n_elem] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
        float local_max          = -INFINITY;

        // Compute thread-local max
        for (int col = col_start; col < p.ncols;) {
#pragma unroll
            for (int i = 0; i < n_elem; i++) {
                const int idx = col + i * step_size;
                local_vals[i] = idx < p.ncols ? x[idx] : -INFINITY;
            }
#pragma unroll
            for (int i = 0; i < n_elem; i++) {
                local_max = fmaxf(local_max, local_vals[i]);
            }
            col += step_size * n_elem;
        }

        // Compute CTA-level max
        local_max = block_reduce<block_reduce_method::MAX>(local_max, shared_vals_max);

        // Store CTA-level max to GMEM
        if (tid == 0) {
            tmp_maxs[blockIdx.x] = local_max;
        }
        g.sync();

        // Compute compute global max from CTA-level maxs
        local_max = -INFINITY;
        for (int i = tid; i < (int) gridDim.x; i += blockDim.x) {
            local_max = fmaxf(local_max, tmp_maxs[i]);
        }
        local_max = block_reduce<block_reduce_method::MAX>(local_max, shared_vals_max);

        // Compute softmax dividends, accumulate divisor
        float tmp_expf = 0.0f;
        for (int col = col_start; col < p.ncols;) {
#pragma unroll
            for (int i = 0; i < n_elem; i++) {
                const int idx = col + i * step_size;
                local_vals[i] = idx < p.ncols ? x[idx] : -INFINITY;
            }
#pragma unroll
            for (int i = 0; i < n_elem; i++) {
                const int idx = col + i * step_size;
                if (idx < p.ncols) {
                    const float tmp = expf(local_vals[i] - local_max);
                    tmp_expf += tmp;
                    dst[idx] = tmp;
                }
            }
            col += step_size * n_elem;
        }

        // Reduce divisor within CTA
        tmp_expf = block_reduce<block_reduce_method::SUM>(tmp_expf, shared_vals_sum);

        // Store CTA-level sum to GMEM
        if (tid == 0) {
            tmp_sums[blockIdx.x] = tmp_expf;
        }
        g.sync();

        // Compute global sum from CTA-level sums
        tmp_expf = 0.0f;
        for (int i = tid; i < (int) gridDim.x; i += blockDim.x) {
            tmp_expf += tmp_sums[i];
        }
        tmp_expf = block_reduce<block_reduce_method::SUM>(tmp_expf, shared_vals_sum);

        // Divide dividend by global sum + store data
        for (int col = col_start; col < p.ncols;) {
#pragma unroll
            for (int i = 0; i < n_elem; i++) {
                const int idx = col + i * step_size;
                local_vals[i] = idx < p.ncols ? dst[idx] : -INFINITY;
            }
#pragma unroll
            for (int i = 0; i < n_elem; i++) {
                const int idx = col + i * step_size;
                if (idx < p.ncols) {
                    dst[idx] = local_vals[i] / tmp_expf;
                }
            }
            col += step_size * n_elem;
        }
    }
}

#ifdef __clang__
#pragma clang diagnostic pop
#endif // __clang__

static __global__ void soft_max_back_f32(
        const float * grad, const float * dstf, float * dst, const int ncols, const float scale) {
    const int tid  = threadIdx.x;
    const int rowx = blockIdx.x;

    grad += int64_t(rowx)*ncols;
    dstf += int64_t(rowx)*ncols;
    dst  += int64_t(rowx)*ncols;

    float dgf_dot = 0.0f; // dot product of dst from forward pass and gradients

    for (int col = tid; col < ncols; col += WARP_SIZE) {
        dgf_dot += dstf[col]*grad[col];
    }

    dgf_dot = warp_reduce_sum(dgf_dot);

    for (int col = tid; col < ncols; col += WARP_SIZE) {
        dst[col] = scale * (grad[col] - dgf_dot) * dstf[col];
    }
}

template<int... Ns, typename T>
static void launch_soft_max_kernels(const float * x, const T * mask, const float * sinks, float * dst,
                             const soft_max_params & p, cudaStream_t stream, dim3 block_dims, dim3 block_nums, size_t nbytes_shared)
{
    const int id       = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    auto launch_kernel = [=](auto I) -> bool {
        constexpr int ncols = decltype(I)::value;
        constexpr int block = (ncols > 1024 ? 1024 : ncols);

        if (p.ncols == ncols) {
            CUDA_SET_SHARED_MEMORY_LIMIT((soft_max_f32<true, ncols, block, T>), smpbo);
            soft_max_f32<true, ncols, block><<<block_nums, block_dims, nbytes_shared, stream>>>
                (x, mask, sinks, dst, p);
            return true;
        }
        return false;
    };

    // unary fold over launch_kernel
    if ((launch_kernel(std::integral_constant<int, Ns>{}) || ...)) {
        return;
    }

    //default case
    CUDA_SET_SHARED_MEMORY_LIMIT((soft_max_f32<true, 0, 0, T>), smpbo);
    soft_max_f32<true, 0, 0><<<block_nums, block_dims, nbytes_shared, stream>>>(x, mask, sinks, dst, p);
}

template <int n_elem_per_thread = 0>
__launch_bounds__(8*WARP_SIZE, 1) static __global__ void soft_max_f32_parallelize_cols(const float * __restrict__ x,
                                                     float * __restrict__ dst,
                                                     float * __restrict__ tmp_maxs,
                                                     float * __restrict__ tmp_sums,
                                                     const soft_max_params p)
// We loop over all instead of parallelizing across gridDim.y as cooperative groups
// currently only support synchronizing the complete grid if not launched as a cluster group
// (which requires CC > 9.0)
// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#grid-synchronization
// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#class-cluster-group
{
    __shared__ float shared_vals[2][32];

    for (int rowx = 0; rowx < p.ne01 * p.ne02 * p.ne03; rowx++) {
        soft_max_f32_parallelize_cols_single_row<n_elem_per_thread>(x + int64_t(rowx) * p.ncols, dst + int64_t(rowx) * p.ncols, tmp_maxs,
                                                                    tmp_sums, shared_vals[0], shared_vals[1], p);
    }
}

template <typename T>
static void soft_max_f32_cuda(const float *                                x,
                              const T *                                    mask,
                              const float *                                sinks,
                              float *                                      dst,
                              const soft_max_params &                      params,
                              cudaStream_t                                 stream,
                              [[maybe_unused]] ggml_backend_cuda_context & ctx) {
    int nth = WARP_SIZE;
    const int64_t ncols_x = params.ncols;

    if (ncols_x <= CUDA_SOFT_MAX_SHORT_NCOLS && params.nrows_x <= INT_MAX) {
        const uint3 ne01_fdv = init_fastdiv_values(params.ne01);
        const uint3 ne02_fdv = init_fastdiv_values(params.ne02);
        const uint3 ne12_fdv = init_fastdiv_values(params.ne12);
        const uint3 ne13_fdv = init_fastdiv_values(params.ne13);
        soft_max_f32_short<<<(params.nrows_x + 255) / 256, 256, 0, stream>>>(x, mask, sinks, dst, params, ne01_fdv, ne02_fdv, ne12_fdv, ne13_fdv);
        return;
    }

    while (nth < ncols_x && nth < CUDA_SOFT_MAX_BLOCK_SIZE) nth *= 2;
    const dim3 block_dims(nth,     1, 1);
    const dim3 block_nums(params.ne01, params.ne02, params.ne03);
    const size_t nbytes_shared = (GGML_PAD(ncols_x, WARP_SIZE) + WARP_SIZE)*sizeof(float);
    static_assert(CUDA_SOFT_MAX_BLOCK_SIZE == 1024, "These values need to be adjusted.");


    const int id       = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;


    if (nbytes_shared <= smpbo) {
        launch_soft_max_kernels<32, 64, 128, 256, 512, 1024, 2048, 4096>(x, mask, sinks, dst, params, stream, block_dims, block_nums, nbytes_shared);
    } else {
        // Parallelize across SMs for top-p/dist-sampling
        // The heuristic for parallelizing rows across SMs vs parallelizing single row & looping over all rows was done on the basis of a B6000 GPU and
        // Can be adapted further for lower-SM-count GPUs, though keeping data in registers should be implemented first as that is the optimal solution.
        if (ggml_cuda_info().devices[id].supports_cooperative_launch &&
            ncols_x / (params.ne01 * params.ne02 * params.ne03) > 8192 && mask == nullptr && sinks == nullptr &&
            params.scale == 1.0f && params.max_bias == 0.0f) {
            ggml_cuda_pool_alloc<float> tmp_maxs_alloc(ctx.pool(), ggml_cuda_info().devices[id].nsm * sizeof(float));
            ggml_cuda_pool_alloc<float> tmp_sums_alloc(ctx.pool(), ggml_cuda_info().devices[id].nsm * sizeof(float));

            void * kernel_args[] = { (void *) &x, (void *) &dst, (void *) &tmp_maxs_alloc.ptr,
                                     (void *) &tmp_sums_alloc.ptr, (void *) const_cast<soft_max_params *>(&params) };

            const int total_threads   = ggml_cuda_info().devices[id].nsm * (WARP_SIZE * 8);
            const int required_n_elem = (params.ncols + total_threads - 1) / total_threads;

            void * kernel_fn = nullptr;
            if (required_n_elem <= 1) {
                kernel_fn = (void *) soft_max_f32_parallelize_cols<1>;
            } else if (required_n_elem <= 2) {
                kernel_fn = (void *) soft_max_f32_parallelize_cols<2>;
            } else if (required_n_elem <= 4) {
                kernel_fn = (void *) soft_max_f32_parallelize_cols<4>;
            } else if (required_n_elem <= 8) {
                kernel_fn = (void *) soft_max_f32_parallelize_cols<8>;
            } else if (required_n_elem <= 16) {
                kernel_fn = (void *) soft_max_f32_parallelize_cols<16>;
            } else if (required_n_elem <= 32) {
                kernel_fn = (void *) soft_max_f32_parallelize_cols<32>;
            } else {
                kernel_fn = (void *) soft_max_f32_parallelize_cols<0>;
            }

            CUDA_CHECK(cudaLaunchCooperativeKernel(kernel_fn,
                                                   dim3(ggml_cuda_info().devices[id].nsm, 1, 1),
                                                   dim3(WARP_SIZE * 8, 1, 1), kernel_args, 0, stream));
        } else {
            const size_t nbytes_shared_low = WARP_SIZE * sizeof(float);
            soft_max_f32<false, 0, 0>
                <<<block_nums, block_dims, nbytes_shared_low, stream>>>(x, mask, sinks, dst, params);
        }
    }
}

static void soft_max_back_f32_cuda(
        const float * grad, const float * dstf, float * dst,
        const int ncols, const int nrows, const float scale, cudaStream_t stream) {
    const dim3 block_dims(WARP_SIZE, 1, 1);
    const dim3 block_nums(nrows,     1, 1);

    soft_max_back_f32<<<block_nums, block_dims, 0, stream>>>(grad, dstf, dst, ncols, scale);
}

void ggml_cuda_op_soft_max(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const float * src0_d = (const float *) src0->data;
    const void  * src1_d = src1 ? (const void *) src1->data : nullptr;
    const void  * src2_d = src2 ? (const void *) src2->data : nullptr;
    float       *  dst_d = (float *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_ASSERT(!src1 || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32); // src1 contains mask and it is optional

    const int64_t nrows_x = ggml_nrows(src0);
    const int64_t nrows_y = src0->ne[1];

    const int64_t ne00 = src0->ne[0];

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);

    const int64_t nb11 = src1 ? src1->nb[1] : 1;
    const int64_t nb12 = src1 ? src1->nb[2] : 1;
    const int64_t nb13 = src1 ? src1->nb[3] : 1;

    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    const uint32_t n_head      = src0->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);


    soft_max_params params = {};
    params.nheads = src0->ne[2];
    params.n_head_log2 = n_head_log2;
    params.ncols = ne00;
    params.nrows_x = nrows_x;
    params.nrows_y = nrows_y;
    params.ne00 = src0->ne[0];
    params.ne01 = src0->ne[1];
    params.ne02 = src0->ne[2];
    params.ne03 = src0->ne[3];
    params.nb11 = nb11;
    params.nb12 = nb12;
    params.nb13 = nb13;
    params.ne12 = ne12;
    params.ne13 = ne13;
    params.scale = scale;
    params.max_bias = max_bias;
    params.m0 = m0;
    params.m1 = m1;

    if (use_f16) {
        soft_max_f32_cuda(src0_d, (const half *) src1_d, (const float *) src2_d, dst_d, params, stream, ctx);
    } else {
        soft_max_f32_cuda(src0_d, (const float *) src1_d, (const float *) src2_d, dst_d, params, stream, ctx);
    }
}

void ggml_cuda_op_soft_max_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // grad
    const ggml_tensor * src1 = dst->src[1]; // forward pass output

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    GGML_ASSERT(max_bias == 0.0f);

    soft_max_back_f32_cuda(src0_d, src1_d, dst_d, ncols, nrows, scale, stream);
}

struct soft_max_entropy_state {
    float m;
    float z;
    float s;
};

static __device__ __forceinline__ soft_max_entropy_state soft_max_entropy_merge(
        soft_max_entropy_state a, soft_max_entropy_state b) {
    if (b.m > a.m) {
        const soft_max_entropy_state t = a;
        a = b;
        b = t;
    }
    if (b.m <= -INFINITY) {
        return a;
    }
    const float d = b.m - a.m;
    if (d > -40.0f) {
        const float e = expf(d);
        a.z += e * b.z;
        a.s += e * (b.s + b.z * d);
    }
    return a;
}

static __device__ __forceinline__ soft_max_entropy_state soft_max_entropy_warp_reduce(soft_max_entropy_state st) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int off = warp_size / 2; off > 0; off >>= 1) {
        st = soft_max_entropy_merge(st, {
            ggml_cuda_shfl_xor(st.m, off, warp_size),
            ggml_cuda_shfl_xor(st.z, off, warp_size),
            ggml_cuda_shfl_xor(st.s, off, warp_size),
        });
    }
    return st;
}

static __device__ __forceinline__ soft_max_entropy_state soft_max_entropy_block_reduce(soft_max_entropy_state st) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    st = soft_max_entropy_warp_reduce(st);

    const int n_warps = blockDim.x / warp_size;
    if (n_warps > 1) {
        __shared__ soft_max_entropy_state smem[1024 / warp_size];
        const int lane = threadIdx.x % warp_size;
        const int wid  = threadIdx.x / warp_size;
        if (lane == 0) {
            smem[wid] = st;
        }
        __syncthreads();
        if (wid == 0) {
            const soft_max_entropy_state init = lane < n_warps ? smem[lane] : soft_max_entropy_state { -INFINITY, 0.0f, 0.0f };
            st = soft_max_entropy_warp_reduce(init);
        }
    }
    return st;
}

static __global__ void soft_max_entropy_f32(
        const char * __restrict__ src0,
        float * __restrict__ dst,
        soft_max_entropy_state * __restrict__ tmp,
        const int64_t ncols,
        const int64_t ne01,
        const int64_t ne02,
        const size_t  nb01,
        const size_t  nb02,
        const size_t  nb03) {
    const int64_t row      = blockIdx.x;
    const int64_t split    = blockIdx.y;
    const int64_t n_splits = gridDim.y;

    const int64_t i3  = row / (ne01 * ne02);
    const int64_t rem = row - i3 * (ne01 * ne02);
    const int64_t i2  = rem / ne01;
    const int64_t i1  = rem - i2 * ne01;

    const float * row_x = (const float *) (src0 + i1*nb01 + i2*nb02 + i3*nb03);

    soft_max_entropy_state st = { -INFINITY, 0.0f, 0.0f };

    const bool    vec4  = (((uintptr_t) row_x) & 15) == 0 && (ncols & 3) == 0;
    const int64_t n     = vec4 ? (ncols >> 2) : ncols;
    const int64_t chunk = (n + n_splits - 1) / n_splits;
    const int64_t c0    = split * chunk;
    const int64_t c1    = c0 + chunk < n ? c0 + chunk : n;

    if (vec4) {
        const float4 * row_x4 = (const float4 *) row_x;
        for (int64_t col = c0 + threadIdx.x; col < c1; col += blockDim.x) {
            const float4 v = row_x4[col];
            st = soft_max_entropy_merge(st, { v.x, 1.0f, 0.0f });
            st = soft_max_entropy_merge(st, { v.y, 1.0f, 0.0f });
            st = soft_max_entropy_merge(st, { v.z, 1.0f, 0.0f });
            st = soft_max_entropy_merge(st, { v.w, 1.0f, 0.0f });
        }
    } else {
        for (int64_t col = c0 + threadIdx.x; col < c1; col += blockDim.x) {
            st = soft_max_entropy_merge(st, { row_x[col], 1.0f, 0.0f });
        }
    }

    st = soft_max_entropy_block_reduce(st);
    if (threadIdx.x == 0) {
        if (tmp) {
            tmp[row * n_splits + split] = st;
        } else {
            dst[row] = st.z > 0.0f ? fmaxf(0.0f, logf(st.z) - st.s / st.z) : 0.0f;
        }
    }
}

static __global__ void soft_max_entropy_reduce_splits_f32(
        const soft_max_entropy_state * __restrict__ tmp,
        float * __restrict__ dst,
        const int64_t n_splits) {
    soft_max_entropy_state st = { -INFINITY, 0.0f, 0.0f };
    for (int64_t i = threadIdx.x; i < n_splits; i += blockDim.x) {
        st = soft_max_entropy_merge(st, tmp[(int64_t) blockIdx.x * n_splits + i]);
    }
    st = soft_max_entropy_block_reduce(st);
    if (threadIdx.x == 0) {
        dst[blockIdx.x] = st.z > 0.0f ? fmaxf(0.0f, logf(st.z) - st.s / st.z) : 0.0f;
    }
}

void ggml_cuda_op_soft_max_entropy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous(dst));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
    const int     nsm   = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;

    // Split wide low-row-count inputs (e.g. temp_ext decode logits) across SMs for full bandwidth utilization
    const int64_t n_splits = (ncols >= 8192 && nrows <= nsm / 2)
        ? std::min<int64_t>(std::min<int64_t>((int64_t) nsm / nrows, ncols / 2048), 64)
        : 1;
    const int64_t chunk_elems = (ncols + n_splits - 1) / n_splits;
    const int64_t max_threads = n_splits > 1 ? (chunk_elems > 16384 ? 512 : 256) : 1024;
    // Keep blockDim.x a multiple of 64 for both 32-lane CUDA/RDNA and 64-lane CDNA wavefronts
    const int64_t num_threads = std::min<int64_t>(max_threads, std::max<int64_t>(64, ((chunk_elems + 63) / 64) * 64));

    ggml_cuda_pool_alloc<soft_max_entropy_state> tmp(ctx.pool());
    if (n_splits > 1) {
        tmp.alloc((size_t) nrows * n_splits);
    }

    soft_max_entropy_f32<<<dim3(nrows, n_splits, 1), dim3(num_threads, 1, 1), 0, ctx.stream()>>>(
        (const char *) src0->data,
        n_splits > 1 ? nullptr : (float *) dst->data,
        tmp.ptr,
        ncols, src0->ne[1], src0->ne[2], src0->nb[1], src0->nb[2], src0->nb[3]);

    if (n_splits > 1) {
        soft_max_entropy_reduce_splits_f32<<<dim3(nrows, 1, 1), dim3(64, 1, 1), 0, ctx.stream()>>>(
            tmp.ptr, (float *) dst->data, n_splits);
    }
}
