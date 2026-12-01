#include "autograd/autograd.h"
#include "autograd/extension/cuda.h"
#include "autograd/extension/cuda_conv2d_value.h"

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using ag::Device;
using ag::Shape;
using ag::Tensor;
using namespace ag::cuda_conv2d_value_v1;

#define REQUIRE(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string(#expr) + " at line " + std::to_string(__LINE__)); } while (false)

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

bool compatible(const Descriptor* descriptor, std::uint64_t tag) {
    return descriptor && descriptor->struct_size == 24 && descriptor->contract_version == 1 &&
           tag != 0 && descriptor->tensor_abi_tag == tag && descriptor->forward;
}

Forward load(const char* provider) {
    // The normal Tensor symbol is already linked. Look up the optional getter
    // only in that mapped provider and keep its reference for process lifetime.
    Dl_info linked{};
    const auto factory = static_cast<Tensor (*)(const Shape&, Device)>(&Tensor::empty);
    REQUIRE(dladdr(reinterpret_cast<void*>(factory), &linked));
    void* handle = dlopen(provider, RTLD_NOLOAD | RTLD_NOW);
    REQUIRE(handle);
    const auto* symbol = dlvsym(handle, "autograd_cuda_cxx_conv2d_value_v1", "AUTOGRAD_CUDA_VALUE_1");
    auto require_owner = [&](const void* address) {
        Dl_info info{};
        REQUIRE(address && dladdr(address, &info) && info.dli_fbase == linked.dli_fbase);
    };
    require_owner(symbol);
    REQUIRE(symbol == dlsym(handle, "autograd_cuda_cxx_conv2d_value_v1"));
    const auto getter = reinterpret_cast<Getter>(symbol);
    const auto* descriptor = getter();
    require_owner(descriptor);
    REQUIRE(getter() == descriptor);
    constexpr auto tag = caller_tensor_abi_tag(true);
    static_assert(tag != 0 && caller_tensor_abi_tag(false) == 0);
    REQUIRE(!compatible(descriptor, tag ^ (std::uint64_t{1} << 32)));
    REQUIRE(!compatible(descriptor, caller_tensor_abi_tag(false)));
    REQUIRE(compatible(descriptor, tag));
    require_owner(reinterpret_cast<const void*>(descriptor->forward));
    std::cout << "descriptor owner=" << linked.dli_fname << " size=" << descriptor->struct_size
              << " tag=0x" << std::hex << tag << std::dec << '\n';
    return descriptor->forward;
}

void invalid_metadata(Forward forward, Device device) {
    auto x = Tensor::ones(Shape{1, 1, 3, 3}, device);
    auto w = Tensor::ones(Shape{1, 1, 3, 3}, device);
    auto b = Tensor::ones(Shape{1}, device);
    auto out = Tensor::empty(Shape{0, 1});
    auto reject = [&](const Tensor* in, const Tensor* weight, const Tensor* bias,
                      std::int32_t pad, Tensor* output) {
        REQUIRE(forward(in, weight, bias, pad, output) == invalid_input);
        REQUIRE(out.empty() && out.device().is_cpu() && (out.shape() == Shape{0, 1}));
    };
    reject(nullptr, &w, &b, 1, &out);
    reject(&x, nullptr, &b, 1, &out);
    reject(&x, &w, nullptr, 1, &out);
    reject(&x, &w, &b, 1, nullptr);
    // Use a genuinely empty Tensor to isolate pointer alias rejection from
    // the separate nonempty check. Aliased failures must not change metadata.
    auto empty = Tensor::empty(Shape{0, 2});
    reject(&empty, &w, &b, 1, &empty);
    reject(&x, &empty, &b, 1, &empty);
    reject(&x, &w, &empty, 1, &empty);
    REQUIRE((empty.shape() == Shape{0, 2}) && empty.empty());
    auto nonempty = Tensor::ones(Shape{1});
    auto nonempty_alias = nonempty;
    reject(&x, &w, &b, 1, &nonempty);
    float sentinel = 0;
    nonempty_alias.copy_to_host(&sentinel, 1);
    REQUIRE(sentinel == 1.0f && nonempty.elements() == 1);
    reject(&x, &w, &b, 0, &out);
    reject(&x, &w, &b, -1, &out);
    reject(&x, &w, &b, std::numeric_limits<std::int32_t>::max(), &out);
    auto rank = x.reshape(Shape{3, 3});
    auto bias_rank = b.reshape(Shape{1, 1});
    auto stride_like = w.reshape(Shape{1, 1, 3, 3, 1});
    reject(&rank, &w, &b, 1, &out);
    reject(&x, &stride_like, &b, 1, &out);
    reject(&x, &w, &bias_rank, 1, &out);
    if (device.is_cpu()) reject(&x, &w, &b, 1, &out);
    else reject(&x, &w, &nonempty, 1, &out);

    // x/w are genuine, exclusive live Tensors. Corrupt logical dimensions
    // without fabricating a Tensor, device pointer or large backing allocation.
    auto& x_shape = const_cast<Shape&>(x.shape());
    for (const auto& bad : {Shape{2, 1, 3, 3}, Shape{1, 2, 3, 3}, Shape{1, 1, 1, 3},
                           Shape{1, 1, 0, 0}, Shape{1, 1, 4, 4}, Shape{1, 1, 513, 513},
                           Shape{1, 1, 46341, 46341},
                           Shape{1, 1, INT64_MAX, INT64_MAX}}) {
        x_shape = bad;
        reject(&x, &w, &b, 1, &out);
    }
    x_shape.sizes[2] = x_shape.sizes[3] = -1;
    reject(&x, &w, &b, 1, &out);
    x_shape = Shape{1, 1, 3, 3};
    auto& w_shape = const_cast<Shape&>(w.shape());
    for (const auto& bad : {Shape{2, 1, 3, 3}, Shape{1, 1, 3, 5}, Shape{1, 1, 4, 4},
                           Shape{1, 1, 5, 5}, Shape{1, 1, 131, 131},
                           Shape{1, 1, INT64_MAX, INT64_MAX}}) {
        w_shape = bad;
        reject(&x, &w, &b, static_cast<std::int32_t>(bad.sizes[2] == 5 ? 2 : 1), &out);
    }
    std::cout << "invalid metadata rejected on " << device << '\n';
}

void parity(Forward forward, Device device, int side, int kernel) {
    const Shape shape{1, 1, side, side};
    std::vector<float> x(side * side), k(kernel * kernel);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = (int((i * 223) % 997) - 488) / 991.0f;
    for (std::size_t i = 0; i < k.size(); ++i) k[i] = (int((i * 37) % 101) - 49) / 107.0f;
    const float bias = -0.123f;
    auto input = Tensor::from_host(x.data(), shape, device);
    auto weight = Tensor::from_host(k.data(), Shape{1, 1, kernel, kernel}, device);
    auto b = Tensor::from_host(&bias, Shape{1}, device);
    auto ordinary = ag::conv2d(ag::Variable(input, false), ag::Variable(weight, false),
                               ag::Variable(b, false), 1, kernel / 2);
    REQUIRE(!ordinary.requires_grad());
    check_cuda(cudaStreamSynchronize(cudaStreamLegacy));
    std::vector<float> expected(x.size()), got(x.size());
    ordinary.value().copy_to_host(expected.data(), expected.size());

    Tensor first;
    for (int rep = 0; rep < 3; ++rep) {
        Tensor out;
        auto previously_empty = out;
        REQUIRE(forward(&input, &weight, &b, kernel / 2, &out) == queued);
        REQUIRE(previously_empty.empty() && out.shape() == shape && out.device() == device);
        int current = -1;
        check_cuda(cudaGetDevice(&current));
        REQUIRE(current == device.index());
        check_cuda(cudaStreamSynchronize(cudaStreamLegacy));
        const auto view = ag::cuda_view(out);
        REQUIRE(view.numel == got.size() && view.data != ag::cuda_view(input).data &&
                view.data != ag::cuda_view(weight).data && view.data != ag::cuda_view(b).data &&
                view.data != ag::cuda_view(ordinary.value()).data);
        if (rep != 0) REQUIRE(view.data != ag::cuda_view(first).data);
        out.copy_to_host(got.data(), got.size());
        REQUIRE(std::memcmp(expected.data(), got.data(), got.size() * sizeof(float)) == 0);
        if (rep == 0) first = std::move(out);
    }
    input = Tensor();
    weight = Tensor();
    b = Tensor();
    first.copy_to_host(got.data(), got.size());
    REQUIRE(std::memcmp(expected.data(), got.data(), got.size() * sizeof(float)) == 0);
    std::cout << "bit parity side=" << side << " kernel=" << kernel
              << " repeats=3 independently owned bytes=" << got.size() * sizeof(float) << '\n';
}

void pending_and_device(Forward forward, Device device, int count) {
    auto x = Tensor::ones(Shape{1, 1, 3, 3}, device);
    auto w = Tensor::ones(Shape{1, 1, 3, 3}, device);
    auto b = Tensor::ones(Shape{1}, device);
    Tensor out;
    if (count > 1) {
        const int other = (device.index() + 1) % count;
        check_cuda(cudaSetDevice(other));
        REQUIRE(forward(&x, &w, &b, 1, &out) == invalid_input && out.empty());
        int current = -1;
        check_cuda(cudaGetDevice(&current));
        REQUIRE(current == other);
        check_cuda(cudaSetDevice(device.index()));
    }
    // A malformed runtime launch sets a real per-thread last error without
    // poisoning the context or submitting a kernel.
    REQUIRE(cudaLaunchKernel(nullptr, dim3(1), dim3(1), nullptr, 0, nullptr) != cudaSuccess);
    const auto pending = cudaPeekAtLastError();
    REQUIRE(pending != cudaSuccess);
    REQUIRE(forward(&x, &w, &b, 0, &out) == invalid_input && out.empty());
    REQUIRE(cudaPeekAtLastError() == pending);
    REQUIRE(forward(&x, &w, &b, 1, &out) == cuda_context_error && out.empty());
    REQUIRE(cudaPeekAtLastError() == pending);
    REQUIRE(cudaGetLastError() == pending);
    int current = -1;
    check_cuda(cudaGetDevice(&current));
    REQUIRE(current == device.index());
    std::cout << "preserved pending error " << cudaGetErrorName(pending) << '\n';
}

void grad_control(Device device) {
    auto x = ag::Variable(Tensor::ones(Shape{1, 1, 3, 3}, device), true);
    auto w = ag::Variable(Tensor::ones(Shape{1, 1, 3, 3}, device), true);
    auto b = ag::Variable(Tensor::ones(Shape{1}, device), true);
    auto result = ag::conv2d(x, w, b, 1, 1);
    REQUIRE(result.requires_grad());
    ag::sum(result).backward();
    check_cuda(cudaStreamSynchronize(cudaStreamLegacy));
    const std::vector<float> expected{4, 6, 4, 6, 9, 6, 4, 6, 4};
    std::vector<float> got(9);
    x.grad().copy_to_host(got.data(), got.size());
    REQUIRE(got == expected);
    w.grad().copy_to_host(got.data(), got.size());
    REQUIRE(got == expected);
    float bias_grad = 0;
    b.grad().copy_to_host(&bias_grad, 1);
    REQUIRE(bias_grad == 9);
    std::cout << "existing grad control passed\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        REQUIRE(argc == 3);
        const auto forward = load(argv[2]);
        const std::string mode = argv[1];
        if (mode == "host") {
            invalid_metadata(forward, Device::cpu());
        } else {
            REQUIRE(mode == "device");
            int count = 0;
            check_cuda(cudaGetDeviceCount(&count));
            REQUIRE(count > 0);
            int ordinal = -1;
            check_cuda(cudaGetDevice(&ordinal));
            cudaDeviceProp props{};
            check_cuda(cudaGetDeviceProperties(&props, ordinal));
            std::cout << "visible devices=" << count << " device=" << ordinal << ' ' << props.name
                      << " sm=" << props.major << props.minor << '\n';
            const auto device = Device::cuda(ordinal);
            invalid_metadata(forward, device);
            pending_and_device(forward, device, count);
            for (int side : {1, 17, 256, 512})
                for (int kernel : {3, 129}) parity(forward, device, side, kernel);
            grad_control(device);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
