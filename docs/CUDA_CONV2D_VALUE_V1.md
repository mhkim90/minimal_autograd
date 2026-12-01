# Optional checked CUDA Conv2d value interface, v1

`<autograd/extension/cuda_conv2d_value.h>` is an opt-in header, not a
new link-time requirement. Qualified Linux x86-64 glibc CUDA shared builds
have one optional C-linkage getter,
`autograd_cuda_cxx_conv2d_value_v1@@AUTOGRAD_CUDA_VALUE_1`. CPU and static
builds do not have it. The shared SONAME remains `libautograd.so.1`.

For eligible GNU C++ / nvcc builds, CMake probes the provider header with
both compilers and compile-links the CUDA driver-entry API the provider
uses, without running CUDA at configure time. Both probes must pass for
every configured build type. Unsupported libstdc++ settings (including
old or debug ABI), per-thread default streams, or an unavailable driver-entry
API in the CUDA headers or link library omit the getter, its version node,
and its focused tests; they do not disable the ordinary CUDA backend.
For a built provider, runtime driver-lookup failures still fail the checked
call before output allocation or launch.

This is **not a C Tensor API**. Only use same-provider C++ Tensor objects.
Establish the exact identity of the already-loaded provider, verify the
ELF symbol version, and verify the getter, descriptor and forward function
all reside in that same mapped image. The getter is inert and returns a
provider-owned static descriptor. Check that the size/version prefix is
readable and is exactly 24/1 before inspecting the other fields. Compare
its tag against your own `caller_tensor_abi_tag(true)`; zero is unsupported.
Pass `true` only with a verified legacy default-stream build and fence,
including other CUDA translation units. Equal Tensor size/alignment alone
is not compatibility. Keep the provider referenced for the process lifetime,
including after any session ends and for all outstanding Tensor handles.
Reject unknown identity, ABI, stream mode or lifetime; do not fall back.

Forward accepts live, usable Tensor handles, a distinct empty output, and
CUDA dense FP32 shapes `[1,1,S,S]`, `[1,1,K,K]`, `[1]`, with `S` in 1–512,
odd `K` in 3–129, fixed stride 1 and `pad == K/2`. The operands must be on
the same CUDA device, in the current context on the calling thread. The
caller retains all operands and the result through a completion fence on
the legacy default stream. Tensor values carry no graph state; a caller
borrowing them from Variables must first reject unexpected grad-bearing
Variables. No im2col or retry is performed.

| Code | Meaning |
| --- | --- |
| 0 | Queued; independent Tensor transferred by nonallocating move |
| 1 | Invalid input, including mismatched current device or context |
| 2 | Unsupported contract/platform (an absent getter is also unsupported) |
| 3 | CUDA context or pending error |
| 4 | Output construction/allocation failed; not necessarily OOM |
| 5 | Immediate launch failure |
| 6 | Internal failure |

All nonzero statuses leave the output unchanged. Malformed metadata is
rejected before using CUDA. Pre-existing CUDA errors are not cleared. A queued
result does not mean completed; discard it on a later asynchronous error and
do not reuse a failed context. There is no added stream fence on success.
On a reported launch error the provider retains all work buffers through a
legacy-stream drain. If even the drain fails, the provider retains them for
process lifetime rather than risking early destruction.
