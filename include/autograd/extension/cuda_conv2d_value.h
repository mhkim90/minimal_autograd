#pragma once
// Optional same-provider C++ extension. No CUDA headers or link-time getter.
#include "autograd/tensor.h"

#include <cstddef>
#include <cstdint>

namespace ag::cuda_conv2d_value_v1 {

using Forward = std::int32_t (*)(const Tensor*, const Tensor*, const Tensor*,
                                std::int32_t, Tensor*) noexcept;
struct Descriptor {
    std::uint32_t struct_size;
    std::uint32_t contract_version;
    std::uint64_t tensor_abi_tag;
    Forward forward;
};
using Getter = const Descriptor* (*)() noexcept;

enum Status : std::int32_t {
    queued = 0,
    invalid_input = 1,
    unsupported = 2,
    cuda_context_error = 3,
    output_allocation_failure = 4,
    launch_failure = 5,
    internal_failure = 6,
};

// Bump on incompatible changes to Tensor, its private representation or
// ownership/deletion conventions, even if sizeof and alignof do not change.
constexpr std::uint16_t tensor_abi_epoch = 1;

// A C++ TU cannot detect stream options in other TUs. Pass true only after
// establishing that the caller's CUDA work and fence use legacy default stream.
// Zero is never compatible. This is not a tag for raw C or foreign objects.
static constexpr std::uint64_t caller_tensor_abi_tag(bool legacy_stream) noexcept {
#if defined(__linux__) && defined(__x86_64__) && defined(__LP64__) && \
    defined(__GLIBC__) && defined(__GLIBCXX__) && \
    defined(__GXX_ABI_VERSION) && __GXX_ABI_VERSION >= 1002 && \
    defined(_GLIBCXX_USE_CXX11_ABI) && _GLIBCXX_USE_CXX11_ABI == 1 && \
    !defined(_GLIBCXX_DEBUG) && !defined(_GLIBCXX_PARALLEL) && \
    !defined(CUDA_API_PER_THREAD_DEFAULT_STREAM) && \
    !defined(__CUDART_API_PER_THREAD_DEFAULT_STREAM)
    static_assert(sizeof(Descriptor) == 24 && alignof(Descriptor) == 8 &&
                  offsetof(Descriptor, struct_size) == 0 &&
                  offsetof(Descriptor, contract_version) == 4 &&
                  offsetof(Descriptor, tensor_abi_tag) == 8 &&
                  offsetof(Descriptor, forward) == 16);
    if (legacy_stream && sizeof(Tensor) == 16 && alignof(Tensor) == 8 &&
        sizeof(Shape) == 24 && alignof(Shape) == 8) {
        return (std::uint64_t{0x4147} << 48) |
               (std::uint64_t{tensor_abi_epoch} << 32) |
               (std::uint64_t{sizeof(Tensor)} << 24) |
               (std::uint64_t{alignof(Tensor)} << 16) |
               (std::uint64_t{1} << 8) | 1;  // libstdc++ C++11 ABI; legacy stream
    }
#else
    (void)legacy_stream;
#endif
    return 0;
}

}  // namespace ag::cuda_conv2d_value_v1

#ifdef AUTOGRAD_CUDA_VALUE_V1_PROVIDER
static_assert(ag::cuda_conv2d_value_v1::caller_tensor_abi_tag(true) != 0,
              "CUDA Conv2d value v1 requires the supported libstdc++ ABI and legacy default stream");
#endif
