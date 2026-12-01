#include "detail/tensor_cuda_ops.h"

#include "detail/tensor_storage.h"

#include <cuda_runtime.h>

#ifdef AUTOGRAD_CUDA_VALUE_V1_PROVIDER
#include "autograd/extension/cuda_conv2d_value.h"

#include <cudaTypedefs.h>

#include <type_traits>
#include <utility>
#endif

#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ag {
namespace {

inline void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::ostringstream os;
        os << what << ": " << cudaGetErrorString(err);
        throw std::runtime_error(os.str());
    }
}

inline int blocks(std::size_t n) {
    return static_cast<int>((n + 255) / 256);
}

inline void finish_kernel(const char* what) {
    check(cudaGetLastError(), what);
}

__global__ void conv2d_im2col_kernel(const float* input, float* col,
                                     int total, int N, int C, int H, int W,
                                     int kH, int kW, int stride, int pad,
                                     int oH, int oW) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int P = oH * oW;
    const int K = C * kH * kW;
    const int p = i % P;
    const int k = (i / P) % K;
    const int n = i / (P * K);
    const int oh = p / oW;
    const int ow = p - oh * oW;
    const int c = k / (kH * kW);
    const int rem = k - c * kH * kW;
    const int kh = rem / kW;
    const int kw = rem - kh * kW;
    const int ih = oh * stride + kh - pad;
    const int iw = ow * stride + kw - pad;
    float value = 0.f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        value = input[((n * C + c) * H + ih) * W + iw];
    }
    col[i] = value;
}

__global__ void conv2d_forward_kernel(const float* input, const float* weight,
                                      const float* bias, float* out,
                                      int total, int N, int C, int H, int W,
                                      int OC, int kH, int kW, int stride,
                                      int pad, int oH, int oW) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int ow = i % oW;
    const int oh = (i / oW) % oH;
    const int oc = (i / (oH * oW)) % OC;
    const int n = i / (OC * oH * oW);
    float value = bias[oc];
    for (int c = 0; c < C; ++c) {
        for (int kh = 0; kh < kH; ++kh) {
            const int ih = oh * stride + kh - pad;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < kW; ++kw) {
                const int iw = ow * stride + kw - pad;
                if (iw < 0 || iw >= W) continue;
                const int in_idx = ((n * C + c) * H + ih) * W + iw;
                const int w_idx = ((oc * C + c) * kH + kh) * kW + kw;
                value += input[in_idx] * weight[w_idx];
            }
        }
    }
    out[i] = value;
}

// Use the same direct kernel and configuration in both forward paths.
static cudaError_t launch_conv2d_direct(const float* input, const float* weight,
                                        const float* bias, float* out,
                                        int total, int N, int C, int H, int W,
                                        int OC, int kH, int kW, int stride,
                                        int pad, int oH, int oW) noexcept {
    void* args[] = {&input, &weight, &bias, &out, &total, &N, &C, &H, &W,
                    &OC, &kH, &kW, &stride, &pad, &oH, &oW};
    return cudaLaunchKernel(reinterpret_cast<const void*>(conv2d_forward_kernel),
                            dim3(blocks(total)), dim3(256), args, 0, nullptr);
}

#ifdef AUTOGRAD_CUDA_VALUE_V1_PROVIDER
using namespace cuda_conv2d_value_v1;

// All Tensor CUDA allocations are made on the primary context via the existing
// factory. Verify that context is already current before using that factory
// (which reselects the device). Ordinals alone do not detect foreign contexts
// on the same device. Resolve via cudart, without a libcuda link dependency.
static Status check_conv2d_context(int device, const float* input,
                                   const float* weight, const float* bias) noexcept {
    if (cudaPeekAtLastError() != cudaSuccess) return cuda_context_error;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess) return cuda_context_error;
    if (current != device) return invalid_input;
    void* get_current_fn = nullptr;
    void* get_attribute_fn = nullptr;
    if (cudaGetDriverEntryPoint("cuCtxGetCurrent", &get_current_fn,
                                cudaEnableLegacyStream) != cudaSuccess ||
        cudaGetDriverEntryPoint("cuPointerGetAttribute", &get_attribute_fn,
                                cudaEnableLegacyStream) != cudaSuccess) {
        return cuda_context_error;
    }
    if (!get_current_fn || !get_attribute_fn) return unsupported;
    const auto get_current = reinterpret_cast<PFN_cuCtxGetCurrent>(get_current_fn);
    const auto get_attribute = reinterpret_cast<PFN_cuPointerGetAttribute>(get_attribute_fn);
    CUcontext context = nullptr;
    if (get_current(&context) != CUDA_SUCCESS || !context) return cuda_context_error;
    for (const float* data : {input, weight, bias}) {
        CUcontext owner = nullptr;
        if (get_attribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT,
                          reinterpret_cast<CUdeviceptr>(data)) != CUDA_SUCCESS) {
            return cuda_context_error;
        }
        if (owner != context) return invalid_input;
    }
    return cudaPeekAtLastError() == cudaSuccess ? queued : cuda_context_error;
}

struct Conv2dWork {
    Tensor input;
    Tensor weight;
    Tensor bias;
    Tensor result;
};

static_assert(std::is_nothrow_move_assignable_v<Tensor> &&
              std::is_nothrow_move_constructible_v<Tensor>);

static std::int32_t checked_conv2d_forward(const Tensor* input, const Tensor* weight,
                                          const Tensor* bias, std::int32_t pad,
                                          Tensor* output) noexcept {
    try {
        if (!input || !weight || !bias || !output || output == input ||
            output == weight || output == bias || !output->empty()) {
            return invalid_input;
        }
        const auto& in = input->shape().sizes;
        const auto& w = weight->shape().sizes;
        const auto& b = bias->shape().sizes;
        if (in.size() != 4 || w.size() != 4 || b.size() != 1 ||
            in[0] != 1 || in[1] != 1 || w[0] != 1 || w[1] != 1 || b[0] != 1 ||
            in[2] < 1 || in[2] > 512 || in[3] != in[2] ||
            w[2] < 3 || w[2] > 129 || w[3] != w[2] || w[2] % 2 != 1 ||
            pad != w[2] / 2) {
            return invalid_input;
        }
        // Bounds above prove signed indexing, coordinates [-64,575], byte
        // counts <= 512*512*4, and the last of <=1024 blocks of 256 threads.
        // Tensor has only canonical dense FP32 storage (no separate strides).
        const int side = static_cast<int>(in[2]);
        const int kernel = static_cast<int>(w[2]);
        const int area = side * side;
        if (input->elements() != static_cast<std::size_t>(area) ||
            weight->elements() != static_cast<std::size_t>(kernel * kernel) ||
            bias->elements() != 1) {
            return invalid_input;
        }
        const auto device = input->device();
        if (!device.is_cuda() || device.index() < 0 ||
            device != weight->device() || device != bias->device()) {
            return invalid_input;
        }
        const auto* x = detail::CudaTensorAccess::cuda_data_const(*input);
        const auto* k = detail::CudaTensorAccess::cuda_data_const(*weight);
        const auto* bias_data = detail::CudaTensorAccess::cuda_data_const(*bias);
        if (!x || !k || !bias_data) return invalid_input;
        const auto context_status = check_conv2d_context(device.index(), x, k, bias_data);
        if (context_status != queued) return context_status;

        std::unique_ptr<Conv2dWork> work;
        try {
            // Tensor::to(same device) is a shallow share without CUDA work.
            work.reset(new Conv2dWork{input->to(device), weight->to(device), bias->to(device),
                                     Tensor::empty(input->shape(), device)});
        } catch (...) {
            return output_allocation_failure;
        }
        auto* dst = detail::CudaTensorAccess::cuda_data_mutable(work->result);
        if (!dst) return internal_failure;
        if (cudaPeekAtLastError() != cudaSuccess) return cuda_context_error;
        const auto launch = launch_conv2d_direct(x, k, bias_data, dst, area,
                                                  1, 1, side, side, 1,
                                                  kernel, kernel, 1, pad, side, side);
        if (launch != cudaSuccess || cudaPeekAtLastError() != cudaSuccess) {
            // A runtime error need not prove that the launch was not submitted.
            // Keep all buffers alive until the legacy stream can be drained.
            if (cudaStreamSynchronize(cudaStreamLegacy) != cudaSuccess) {
                // No completion proof: retain ownership for process lifetime.
                // The failed context is not reusable under this contract.
                (void)work.release();
            }
            return launch_failure;
        }
        // Tensor's implicit move only moves its shared_ptr; the original empty
        // output has no device buffer or allocation to transfer or release.
        *output = std::move(work->result);
        return queued;
    } catch (...) {
        return internal_failure;
    }
}

static constexpr Descriptor conv2d_value_descriptor{
    24, 1, caller_tensor_abi_tag(true), checked_conv2d_forward};
#endif

__global__ void conv2d_backward_input_kernel(float* out, const float* g,
                                             const float* weight, int total,
                                             int N, int C, int H, int W,
                                             int OC, int kH, int kW,
                                             int stride, int pad,
                                             int oH, int oW) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int w = i % W;
    const int h = (i / W) % H;
    const int c = (i / (H * W)) % C;
    const int n = i / (C * H * W);
    float value = 0.f;
    for (int oc = 0; oc < OC; ++oc) {
        for (int kh = 0; kh < kH; ++kh) {
            const int oh_num = h + pad - kh;
            if (oh_num < 0 || oh_num % stride != 0) continue;
            const int oh = oh_num / stride;
            if (oh < 0 || oh >= oH) continue;
            for (int kw = 0; kw < kW; ++kw) {
                const int ow_num = w + pad - kw;
                if (ow_num < 0 || ow_num % stride != 0) continue;
                const int ow = ow_num / stride;
                if (ow < 0 || ow >= oW) continue;
                const int w_idx = ((oc * C + c) * kH + kh) * kW + kw;
                const int g_idx = ((n * OC + oc) * oH + oh) * oW + ow;
                value += weight[w_idx] * g[g_idx];
            }
        }
    }
    out[i] = value;
}

__global__ void conv2d_backward_weight_kernel(float* out, const float* g,
                                              const float* col, int total,
                                              int N, int C, int K, int P,
                                              int OC, int kH, int kW,
                                              int oH, int oW) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int kw = i % kW;
    const int kh = (i / kW) % kH;
    const int c = (i / (kH * kW)) % C;
    const int oc = i / (C * kH * kW);
    float value = 0.f;
    for (int n = 0; n < N; ++n) {
        for (int oh = 0; oh < oH; ++oh) {
            for (int ow = 0; ow < oW; ++ow) {
                const int p = oh * oW + ow;
                const int col_idx =
                    (n * K + c * kH * kW + kh * kW + kw) * P + p;
                const int g_idx = ((n * OC + oc) * oH + oh) * oW + ow;
                value += col[col_idx] * g[g_idx];
            }
        }
    }
    out[i] = value;
}

__global__ void conv2d_backward_bias_kernel(float* out, const float* g,
                                            int total, int N, int OC,
                                            int oH, int oW) {
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    if (oc >= total) return;
    float value = 0.f;
    for (int n = 0; n < N; ++n) {
        for (int oh = 0; oh < oH; ++oh) {
            for (int ow = 0; ow < oW; ++ow) {
                value += g[((n * OC + oc) * oH + oh) * oW + ow];
            }
        }
    }
    out[oc] = value;
}

__global__ void maxpool2d_forward_kernel(const float* input, float* out,
                                         float* mask, int total,
                                         int N, int C, int H, int W,
                                         int kH, int kW, int stride,
                                         int oH, int oW) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int ow = i % oW;
    const int oh = (i / oW) % oH;
    const int c = (i / (oH * oW)) % C;
    const int n = i / (C * oH * oW);
    int best_k = 0;
    float best = input[((n * C + c) * H + oh * stride) * W + ow * stride];
    for (int kh = 0; kh < kH; ++kh) {
        for (int kw = 0; kw < kW; ++kw) {
            if (kh == 0 && kw == 0) continue;
            const int ih = oh * stride + kh;
            const int iw = ow * stride + kw;
            const float value = input[((n * C + c) * H + ih) * W + iw];
            if (value > best) {
                best = value;
                best_k = kh * kW + kw;
            }
        }
    }
    out[i] = best;
    mask[i] = static_cast<float>(best_k);
}

__global__ void maxpool2d_backward_kernel(float* out, const float* g,
                                          const float* mask, int total,
                                          int N, int C, int H, int W,
                                          int kH, int kW, int stride,
                                          int oH, int oW) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int w = i % W;
    const int h = (i / W) % H;
    const int c = (i / (H * W)) % C;
    const int n = i / (C * H * W);
    float value = 0.f;
    for (int oh = 0; oh < oH; ++oh) {
        const int kh = h - oh * stride;
        if (kh < 0 || kh >= kH) continue;
        for (int ow = 0; ow < oW; ++ow) {
            const int kw = w - ow * stride;
            if (kw < 0 || kw >= kW) continue;
            const int out_idx = ((n * C + c) * oH + oh) * oW + ow;
            if (static_cast<int>(mask[out_idx]) == kh * kW + kw) {
                value += g[out_idx];
            }
        }
    }
    out[i] = value;
}

}  // namespace

#ifdef AUTOGRAD_CUDA_VALUE_V1_PROVIDER
extern "C" __attribute__((visibility("default")))
const cuda_conv2d_value_v1::Descriptor* autograd_cuda_cxx_conv2d_value_v1() noexcept {
    return &conv2d_value_descriptor;
}
#endif

namespace detail {
namespace {

inline void set_device(const Tensor& tensor, const char* what) {
    check(cudaSetDevice(tensor.device().index()), what);
}

inline const float* tensor_data(const Tensor& tensor) {
    return CudaTensorAccess::cuda_data_const(tensor);
}

inline float* tensor_data(Tensor& tensor) {
    return CudaTensorAccess::cuda_data_mutable(tensor);
}

int spatial_extent(int input, int kernel, int stride, int pad,
                   const char* what) {
    if (input <= 0 || kernel <= 0 || stride <= 0 || pad < 0) {
        throw std::invalid_argument(std::string(what) +
                                    ": invalid kernel geometry");
    }
    const int span = input + 2 * pad - kernel;
    if (span < 0 || span % stride != 0) {
        throw std::invalid_argument(std::string(what) +
                                    ": output extent is not integral");
    }
    return span / stride + 1;
}

}  // namespace

Tensor cuda_tensor_conv2d_nchw_forward(const Tensor& input,
                                       const Tensor& weight,
                                       const Tensor& bias, int stride,
                                       int pad, bool save_col,
                                       Tensor& saved_col) {
    const int N = static_cast<int>(input.shape()[0]);
    const int C = static_cast<int>(input.shape()[1]);
    const int H = static_cast<int>(input.shape()[2]);
    const int W = static_cast<int>(input.shape()[3]);
    const int OC = static_cast<int>(weight.shape()[0]);
    const int kH = static_cast<int>(weight.shape()[2]);
    const int kW = static_cast<int>(weight.shape()[3]);
    const int oH = spatial_extent(H, kH, stride, pad, "cuda_conv2d");
    const int oW = spatial_extent(W, kW, stride, pad, "cuda_conv2d");
    if (save_col) {
        const int K = C * kH * kW;
        const int P = oH * oW;
        saved_col = Tensor::empty(Shape{N, K, P}, input.device());
    }
    Tensor out = Tensor::empty(Shape{N, OC, oH, oW}, input.device());
    if (out.elements() == 0) return out;
    set_device(input, "cuda_tensor_conv2d_nchw_forward");
    if (save_col && saved_col.elements() > 0) {
        conv2d_im2col_kernel<<<blocks(saved_col.elements()), 256>>>(
            tensor_data(input), tensor_data(saved_col),
            static_cast<int>(saved_col.elements()), N, C, H, W,
            kH, kW, stride, pad, oH, oW);
        finish_kernel("cuda_tensor_conv2d_nchw_im2col");
    }
    (void)launch_conv2d_direct(tensor_data(input), tensor_data(weight), tensor_data(bias),
                               tensor_data(out), static_cast<int>(out.elements()),
                               N, C, H, W, OC, kH, kW, stride, pad, oH, oW);
    finish_kernel("cuda_tensor_conv2d_nchw_forward");
    return out;
}

Tensor cuda_tensor_conv2d_nchw_backward_input(const Tensor& g,
                                              const Tensor& weight,
                                              int N, int C, int H, int W,
                                              int kH, int kW, int stride,
                                              int pad) {
    const int oH = spatial_extent(H, kH, stride, pad,
                                  "cuda_conv2d_backward_input");
    const int oW = spatial_extent(W, kW, stride, pad,
                                  "cuda_conv2d_backward_input");
    const int OC = static_cast<int>(weight.shape()[0]);
    Tensor out = Tensor::empty(Shape{N, C, H, W}, g.device());
    if (out.elements() == 0) return out;
    set_device(g, "cuda_tensor_conv2d_nchw_backward_input");
    conv2d_backward_input_kernel<<<blocks(out.elements()), 256>>>(
        tensor_data(out), tensor_data(g), tensor_data(weight),
        static_cast<int>(out.elements()), N, C, H, W, OC,
        kH, kW, stride, pad, oH, oW);
    finish_kernel("cuda_tensor_conv2d_nchw_backward_input");
    return out;
}

Tensor cuda_tensor_conv2d_nchw_backward_weight(const Tensor& g,
                                               const Tensor& col,
                                               const Shape& weight_shape) {
    const int N = static_cast<int>(col.shape()[0]);
    const int OC = static_cast<int>(weight_shape[0]);
    const int C = static_cast<int>(weight_shape[1]);
    const int kH = static_cast<int>(weight_shape[2]);
    const int kW = static_cast<int>(weight_shape[3]);
    const int K = C * kH * kW;
    const int oH = static_cast<int>(g.shape()[2]);
    const int oW = static_cast<int>(g.shape()[3]);
    const int P = oH * oW;
    Tensor out = Tensor::empty(weight_shape, g.device());
    if (out.elements() == 0) return out;
    set_device(g, "cuda_tensor_conv2d_nchw_backward_weight");
    conv2d_backward_weight_kernel<<<blocks(out.elements()), 256>>>(
        tensor_data(out), tensor_data(g), tensor_data(col),
        static_cast<int>(out.elements()), N, C, K, P, OC, kH, kW, oH, oW);
    finish_kernel("cuda_tensor_conv2d_nchw_backward_weight");
    return out;
}

Tensor cuda_tensor_conv2d_nchw_backward_bias(const Tensor& g) {
    const int N = static_cast<int>(g.shape()[0]);
    const int OC = static_cast<int>(g.shape()[1]);
    const int oH = static_cast<int>(g.shape()[2]);
    const int oW = static_cast<int>(g.shape()[3]);
    Tensor out = Tensor::empty(Shape{OC}, g.device());
    if (out.elements() == 0) return out;
    set_device(g, "cuda_tensor_conv2d_nchw_backward_bias");
    conv2d_backward_bias_kernel<<<blocks(out.elements()), 256>>>(
        tensor_data(out), tensor_data(g), OC, N, OC, oH, oW);
    finish_kernel("cuda_tensor_conv2d_nchw_backward_bias");
    return out;
}

Tensor cuda_tensor_maxpool2d_nchw_forward(const Tensor& input,
                                          int kH, int kW, int stride,
                                          Tensor& saved_mask) {
    const int N = static_cast<int>(input.shape()[0]);
    const int C = static_cast<int>(input.shape()[1]);
    const int H = static_cast<int>(input.shape()[2]);
    const int W = static_cast<int>(input.shape()[3]);
    const int oH = spatial_extent(H, kH, stride, 0, "cuda_max_pool2d");
    const int oW = spatial_extent(W, kW, stride, 0, "cuda_max_pool2d");
    Tensor out = Tensor::empty(Shape{N, C, oH, oW}, input.device());
    saved_mask = Tensor::empty(out.shape(), input.device());
    if (out.elements() == 0) return out;
    set_device(input, "cuda_tensor_maxpool2d_nchw_forward");
    maxpool2d_forward_kernel<<<blocks(out.elements()), 256>>>(
        tensor_data(input), tensor_data(out), tensor_data(saved_mask),
        static_cast<int>(out.elements()), N, C, H, W,
        kH, kW, stride, oH, oW);
    finish_kernel("cuda_tensor_maxpool2d_nchw_forward");
    return out;
}

Tensor cuda_tensor_maxpool2d_nchw_backward(const Tensor& g,
                                           const Tensor& mask,
                                           int N, int C, int H, int W,
                                           int kH, int kW, int stride) {
    const int oH = spatial_extent(H, kH, stride, 0,
                                  "cuda_max_pool2d_backward");
    const int oW = spatial_extent(W, kW, stride, 0,
                                  "cuda_max_pool2d_backward");
    Tensor out = Tensor::empty(Shape{N, C, H, W}, g.device());
    if (out.elements() == 0) return out;
    set_device(g, "cuda_tensor_maxpool2d_nchw_backward");
    maxpool2d_backward_kernel<<<blocks(out.elements()), 256>>>(
        tensor_data(out), tensor_data(g), tensor_data(mask),
        static_cast<int>(out.elements()), N, C, H, W,
        kH, kW, stride, oH, oW);
    finish_kernel("cuda_tensor_maxpool2d_nchw_backward");
    return out;
}

}  // namespace detail
}  // namespace ag
