cmake_minimum_required(VERSION 3.14)

# Source/package API 1.x; package selection is not a universal ABI promise.
project(autograd VERSION 1.0.0 LANGUAGES CXX)

# C++17 is enforced per-target via target_compile_features below so we do not
# mutate the parent's global CMAKE_CXX_STANDARD when this project is added
# via add_subdirectory(...). When this IS the top-level CMake project we
# additionally pin the global standard so other targets compiled here pick
# up C++17 without per-target repetition.
set(_AUTOGRAD_CXX_STD 17)

# Top-level vs embedded detection. PROJECT_IS_TOP_LEVEL is CMake 3.21+, so we
# stay on the 3.14-compatible CMAKE_SOURCE_DIR / PROJECT_SOURCE_DIR comparison.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_AUTOGRAD_IS_TOP_LEVEL TRUE)
    set(CMAKE_CXX_STANDARD ${_AUTOGRAD_CXX_STD})
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
else()
    set(_AUTOGRAD_IS_TOP_LEVEL FALSE)
endif()

# ----------------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------------
# Tests default to ON only when this project is the top-level CMake project.
# All tests/examples are OFF by default when consumed via add_subdirectory(...)
# so embedding projects do not inherit them and may opt in explicitly.
option(AUTOGRAD_BUILD_TESTS "Build the in-tree test suite" ${_AUTOGRAD_IS_TOP_LEVEL})
option(AUTOGRAD_BUILD_ADVANCED_OPS "Build advanced/extended ops and tests" OFF)
option(AUTOGRAD_BUILD_EXAMPLES "Build README/example executables" OFF)
option(AUTOGRAD_USE_CUDA "Build the optional CUDA backend" OFF)
option(AUTOGRAD_BUILD_SHARED "Build autograd as a shared library" OFF)
option(BUILD_SHARED_LIBS "Build autograd as a shared library" OFF)

# ----------------------------------------------------------------------------
# Required and optional dependencies
# ----------------------------------------------------------------------------
find_package(Eigen3 REQUIRED)

find_package(OpenMP)
set(_AUTOGRAD_HAS_OPENMP FALSE)
if(OpenMP_CXX_FOUND)
    set(_AUTOGRAD_HAS_OPENMP TRUE)
endif()

if(AUTOGRAD_USE_CUDA)
    if(CMAKE_VERSION VERSION_LESS 3.18)
        message(FATAL_ERROR "AUTOGRAD_USE_CUDA requires CMake 3.18+")
    endif()
    set(AUTOGRAD_CUDA_ARCHITECTURES "" CACHE STRING
        "CUDA architectures for autograd; defaults to CMAKE_CUDA_ARCHITECTURES or 75")
    if(NOT AUTOGRAD_CUDA_ARCHITECTURES)
        if(CMAKE_CUDA_ARCHITECTURES)
            set(AUTOGRAD_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
        else()
            set(AUTOGRAD_CUDA_ARCHITECTURES "75")
        endif()
        set(AUTOGRAD_CUDA_ARCHITECTURES "${AUTOGRAD_CUDA_ARCHITECTURES}" CACHE STRING
            "CUDA architectures for autograd; defaults to CMAKE_CUDA_ARCHITECTURES or 75"
            FORCE)
    endif()
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "${AUTOGRAD_CUDA_ARCHITECTURES}")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

# ----------------------------------------------------------------------------
# Library
# ----------------------------------------------------------------------------
set(_AUTOGRAD_LIB_SOURCES
    src/cpu/tensor_ops_elementwise.cpp
    src/cpu/tensor_ops_shape.cpp
    src/cpu/tensor_ops_nn.cpp
    src/cpu/tensor_ops_spectral_optimizer.cpp
    src/core/tensor.cpp
    src/core/cuda_view.cpp
    src/core/variable.cpp
    src/core/ops.cpp
    src/core/loss.cpp
    src/core/module.cpp
    src/core/optim.cpp
    src/core/conv.cpp
    src/core/norm.cpp
    src/core/diffusion.cpp
    src/core/fft.cpp
)

set(_AUTOGRAD_LIBRARY_TYPE STATIC)
if(BUILD_SHARED_LIBS)
    set(_AUTOGRAD_LIBRARY_TYPE SHARED)
endif()

add_library(autograd ${_AUTOGRAD_LIBRARY_TYPE} ${_AUTOGRAD_LIB_SOURCES})
add_library(autograd::autograd ALIAS autograd)

if(AUTOGRAD_USE_CUDA)
    set(_autograd_cuda_enabled 1)
else()
    set(_autograd_cuda_enabled 0)
endif()
set_target_properties(autograd PROPERTIES
    AUTOGRAD_CUDA_ENABLED "${_autograd_cuda_enabled}"
    EXPORT_PROPERTIES AUTOGRAD_CUDA_ENABLED)

set_target_properties(autograd PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD ${_AUTOGRAD_CXX_STD}
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF)

target_compile_features(autograd PUBLIC cxx_std_${_AUTOGRAD_CXX_STD})

target_include_directories(autograd PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

target_link_libraries(autograd PRIVATE
    $<BUILD_INTERFACE:Eigen3::Eigen>)

if(_AUTOGRAD_HAS_OPENMP)
    target_link_libraries(autograd PUBLIC OpenMP::OpenMP_CXX)
endif()

set(_autograd_cuda_value_v1 FALSE)

# Use the source-file try_compile signature available in CMake 3.18. It
# propagates the compiler, toolchain and language/per-config flags. Mirror
# inherited target options/definitions as usage requirements so language and
# config generator expressions are evaluated in the actual probe compilation.
function(_autograd_check_cuda_value_v1 result)
    set(_probe_dir "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/AutogradCudaValueV1Probe")
    file(MAKE_DIRECTORY "${_probe_dir}")
    file(WRITE "${_probe_dir}/abi.cpp" [=[
#include "autograd/extension/cuda_conv2d_value.h"
int main() {}
]=])
    file(WRITE "${_probe_dir}/driver_api.cu" [=[
#include <cuda_runtime.h>
#include "autograd/extension/cuda_conv2d_value.h"
#include <cudaTypedefs.h>

// Compile and link only; do not run or require a device at configure time.
int main() {
    void* current = nullptr;
    void* attribute = nullptr;
    if (cudaGetDriverEntryPoint("cuCtxGetCurrent", &current, cudaEnableLegacyStream) != cudaSuccess ||
        cudaGetDriverEntryPoint("cuPointerGetAttribute", &attribute, cudaEnableLegacyStream) != cudaSuccess ||
        !current || !attribute) return 1;
    CUcontext context = nullptr;
    return reinterpret_cast<PFN_cuCtxGetCurrent>(current)(&context) != CUDA_SUCCESS ||
           reinterpret_cast<PFN_cuPointerGetAttribute>(attribute)(
               &context, CU_POINTER_ATTRIBUTE_CONTEXT, CUdeviceptr{}) != CUDA_SUCCESS;
}
]=])
    add_library(_autograd_cuda_value_v1_probe_usage INTERFACE IMPORTED)
    get_property(_options TARGET autograd PROPERTY COMPILE_OPTIONS)
    get_property(_target_definitions TARGET autograd PROPERTY COMPILE_DEFINITIONS)
    get_directory_property(_definitions COMPILE_DEFINITIONS)
    get_property(_includes TARGET autograd PROPERTY INCLUDE_DIRECTORIES)
    set_target_properties(_autograd_cuda_value_v1_probe_usage PROPERTIES
        INTERFACE_COMPILE_OPTIONS "${_options}"
        INTERFACE_COMPILE_DEFINITIONS "${_definitions};${_target_definitions};AUTOGRAD_CUDA_VALUE_V1_PROVIDER"
        INTERFACE_INCLUDE_DIRECTORIES "${_includes}")
    set(_probe_libs _autograd_cuda_value_v1_probe_usage CUDA::cudart Eigen3::Eigen)
    if(_AUTOGRAD_HAS_OPENMP)
        list(APPEND _probe_libs OpenMP::OpenMP_CXX)
    endif()

    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    if(CMAKE_CONFIGURATION_TYPES)
        set(_configs ${CMAKE_CONFIGURATION_TYPES})
    elseif(CMAKE_BUILD_TYPE)
        set(_configs "${CMAKE_BUILD_TYPE}")
    else()
        set(_configs "__no_build_type__")
    endif()
    set(_qualified TRUE)
    foreach(_config IN LISTS _configs)
        set(CMAKE_TRY_COMPILE_CONFIGURATION "${_config}")
        set(_label "${_config}")
        if(_config STREQUAL "__no_build_type__")
            set(CMAKE_TRY_COMPILE_CONFIGURATION "")
            set(_label default)
        endif()
        try_compile(_cxx_ok "${_probe_dir}/cxx" "${_probe_dir}/abi.cpp"
            CXX_STANDARD ${_AUTOGRAD_CXX_STD} CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
            LINK_LIBRARIES ${_probe_libs} OUTPUT_VARIABLE _cxx_log)
        try_compile(_cuda_ok "${_probe_dir}/cuda" "${_probe_dir}/driver_api.cu"
            CUDA_STANDARD ${_AUTOGRAD_CXX_STD} CUDA_STANDARD_REQUIRED ON
            CMAKE_FLAGS "-DCMAKE_CUDA_ARCHITECTURES:STRING=${AUTOGRAD_CUDA_ARCHITECTURES}"
            LINK_LIBRARIES ${_probe_libs} OUTPUT_VARIABLE _cuda_log)
        file(WRITE "${_probe_dir}/cxx-${_label}.log" "${_cxx_log}")
        file(WRITE "${_probe_dir}/cuda-${_label}.log" "${_cuda_log}")
        message(STATUS "CUDA Conv2d value v1 probes (${_label}): CXX=${_cxx_ok}, CUDA=${_cuda_ok}")
        if(NOT _cxx_ok OR NOT _cuda_ok)
            set(_qualified FALSE)
        endif()
        unset(_cxx_ok CACHE)
        unset(_cuda_ok CACHE)
    endforeach()
    if(NOT _qualified)
        message(STATUS "Omitting optional CUDA Conv2d value v1; see ${_probe_dir} for probe output")
    endif()
    set(${result} ${_qualified} PARENT_SCOPE)
endfunction()

if(AUTOGRAD_USE_CUDA)
    # The backend macro is an implementation detail of the built library. It
    # must not become part of the installed normal target's ABI contract.
    target_compile_definitions(autograd PRIVATE AUTOGRAD_USE_CUDA)
    target_sources(autograd PRIVATE
        src/core/tensor_dispatch_cuda_elementwise.cpp
        src/core/tensor_dispatch_cuda_shape.cpp
        src/core/tensor_dispatch_cuda_nn.cpp
        src/core/tensor_dispatch_cuda_spectral_optimizer.cpp
        src/cuda/tensor_ops_elementwise.cu
        src/cuda/tensor_ops_shape.cu
        src/cuda/tensor_ops_nn.cu
        src/cuda/tensor_ops_spectral_optimizer.cu
        src/cuda/tensor_storage_runtime.cu)
    if(_AUTOGRAD_LIBRARY_TYPE STREQUAL "SHARED")
        # A shared library records cudart in its own runtime dependency list;
        # consumers of the normal target do not need to discover the toolkit.
        target_link_libraries(autograd PRIVATE CUDA::cudart)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
           CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND
           CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
           CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
            _autograd_check_cuda_value_v1(_autograd_cuda_value_v1)
            if(_autograd_cuda_value_v1)
                target_compile_definitions(autograd PRIVATE AUTOGRAD_CUDA_VALUE_V1_PROVIDER)
                # Check the actual host ABI flags, not just the nvcc host pass.
                target_compile_options(autograd PRIVATE
                    "$<$<COMPILE_LANGUAGE:CXX>:-include${CMAKE_CURRENT_SOURCE_DIR}/include/autograd/extension/cuda_conv2d_value.h>")
                set(_cuda_value_map "${CMAKE_CURRENT_SOURCE_DIR}/cmake/autograd_cuda_value_v1.map")
                target_link_options(autograd PRIVATE "LINKER:--version-script,${_cuda_value_map}")
                set_property(TARGET autograd APPEND PROPERTY LINK_DEPENDS "${_cuda_value_map}")
            endif()
        endif()
    else()
        # Static consumers need cudart at their final link, but must not
        # inherit CUDA headers or the backend compile definition.
        target_link_libraries(autograd PUBLIC $<LINK_ONLY:CUDA::cudart>)
    endif()
    set_target_properties(autograd PROPERTIES
        CUDA_STANDARD ${_AUTOGRAD_CXX_STD}
        CUDA_ARCHITECTURES "${AUTOGRAD_CUDA_ARCHITECTURES}")
else()
    target_sources(autograd PRIVATE
        src/core/tensor_dispatch_cpu_elementwise.cpp
        src/core/tensor_dispatch_cpu_shape.cpp
        src/core/tensor_dispatch_cpu_nn.cpp
        src/core/tensor_dispatch_cpu_spectral_optimizer.cpp
        src/core/cuda_runtime_stubs.cpp)
endif()

# ----------------------------------------------------------------------------
# Explicit expert dependency boundary
# ----------------------------------------------------------------------------
# Explicit Eigen/CUDA extension consumers opt into this target. It is exported separately
# so a component-free find_package(autograd) does not even create the expert
# imported target.
add_library(autograd_expert INTERFACE)
add_library(autograd::autograd_expert ALIAS autograd_expert)
target_link_libraries(autograd_expert INTERFACE
    autograd::autograd Eigen3::Eigen)
if(AUTOGRAD_USE_CUDA)
    target_link_libraries(autograd_expert INTERFACE CUDA::cudart)
endif()

# ----------------------------------------------------------------------------
# Install rules + exported CMake targets
# ----------------------------------------------------------------------------
include(GNUInstallDirs)

install(TARGETS autograd
    EXPORT autogradTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(TARGETS autograd_expert
    EXPORT autogradExpertTargets)

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT autogradTargets
    FILE autogradTargets.cmake
    NAMESPACE autograd::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autograd)

install(EXPORT autogradExpertTargets
    FILE autogradExpertTargets.cmake
    NAMESPACE autograd::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autograd)

# Build the @autograd_extra_deps@ substitution. The value is either empty
# (no extra find_dependency blocks) or one or more multi-line `set(...)`
# invocations that turn on the corresponding find_dependency branch in the
# installed autogradConfig.cmake. The flag values are evaluated at install
# time so consumers see exactly what was built.
set(autograd_extra_deps "")
if(OpenMP_CXX_FOUND)
    set(autograd_extra_deps
        "set(_AUTOGRAD_HAS_OPENMP TRUE)")
endif()
if(AUTOGRAD_USE_CUDA)
    set(autograd_extra_deps
        "${autograd_extra_deps}\nset(_AUTOGRAD_HAS_CUDA TRUE)")
endif()
if(_AUTOGRAD_LIBRARY_TYPE STREQUAL "SHARED")
    set(autograd_extra_deps
        "${autograd_extra_deps}\nset(_AUTOGRAD_IS_SHARED TRUE)")
else()
    set(autograd_extra_deps
        "${autograd_extra_deps}\nset(_AUTOGRAD_IS_SHARED FALSE)")
endif()

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/autogradConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/autogradConfig.cmake"
    @ONLY)

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/autogradConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/autogradConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/autogradConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/autograd)

# ----------------------------------------------------------------------------
# Tests (default ON at top-level only; OFF when embedded)
# ----------------------------------------------------------------------------
if(AUTOGRAD_BUILD_TESTS)
    enable_testing()

    # In-tree selectors never propagate through the provider interface.
    set(_autograd_test_cuda_enabled ${_autograd_cuda_enabled})

    add_executable(test_core test/test_core.cpp)
    target_link_libraries(test_core PRIVATE autograd::autograd)
    target_include_directories(test_core PRIVATE test)
    add_test(NAME test_core COMMAND test_core)

    add_executable(test_shape_device test/test_shape_device.cpp)
    target_link_libraries(test_shape_device PRIVATE autograd::autograd)
    target_include_directories(test_shape_device PRIVATE test)
    add_test(NAME test_shape_device COMMAND test_shape_device)

    add_executable(test_tensor test/test_tensor.cpp)
    target_include_directories(test_tensor PRIVATE test)
    target_link_libraries(test_tensor PRIVATE autograd::autograd_expert)
    add_test(NAME test_tensor COMMAND test_tensor)

    add_executable(test_autograd_core test/test_autograd_core.cpp)
    target_link_libraries(test_autograd_core PRIVATE autograd::autograd)
    target_include_directories(test_autograd_core PRIVATE test)
    add_test(NAME test_autograd_core COMMAND test_autograd_core)

    add_executable(test_cpu_ops test/test_cpu_ops.cpp)
    target_link_libraries(test_cpu_ops PRIVATE autograd::autograd)
    target_include_directories(test_cpu_ops PRIVATE test)
    add_test(NAME test_cpu_ops COMMAND test_cpu_ops)

    add_executable(test_nn test/test_nn.cpp)
    target_link_libraries(test_nn PRIVATE autograd::autograd)
    add_test(NAME test_nn COMMAND test_nn)

    add_executable(test_oop_training test/test_oop_training.cpp)
    target_link_libraries(test_oop_training PRIVATE autograd::autograd)
    target_include_directories(test_oop_training PRIVATE test)
    add_test(NAME test_oop_training COMMAND test_oop_training)

    add_executable(test_oop_conv test/test_oop_conv.cpp)
    target_link_libraries(test_oop_conv PRIVATE autograd::autograd)
    target_include_directories(test_oop_conv PRIVATE test)
    add_test(NAME test_oop_conv COMMAND test_oop_conv)

    add_executable(test_oop_norm test/test_oop_norm.cpp)
    target_link_libraries(test_oop_norm PRIVATE autograd::autograd)
    target_include_directories(test_oop_norm PRIVATE test)
    add_test(NAME test_oop_norm COMMAND test_oop_norm)

    add_executable(test_oop_diffusion test/test_oop_diffusion.cpp)
    target_link_libraries(test_oop_diffusion PRIVATE autograd::autograd)
    target_include_directories(test_oop_diffusion PRIVATE test)
    add_test(NAME test_oop_diffusion COMMAND test_oop_diffusion)

    add_executable(test_oop_fft test/test_oop_fft.cpp)
    target_link_libraries(test_oop_fft PRIVATE autograd::autograd)
    target_include_directories(test_oop_fft PRIVATE test)
    add_test(NAME test_oop_fft COMMAND test_oop_fft)

    add_executable(test_conv test/test_conv.cpp)
    target_link_libraries(test_conv PRIVATE autograd::autograd)
    target_include_directories(test_conv PRIVATE test)
    add_test(NAME test_conv COMMAND test_conv)

    add_executable(test_fft test/test_fft.cpp)
    target_link_libraries(test_fft PRIVATE autograd::autograd)
    target_include_directories(test_fft PRIVATE test)
    add_test(NAME test_fft COMMAND test_fft)

    add_executable(test_characterization test/test_characterization.cpp)
    target_link_libraries(test_characterization PRIVATE autograd::autograd)
    target_include_directories(test_characterization PRIVATE test)
    add_test(NAME test_characterization COMMAND test_characterization)

    if(AUTOGRAD_USE_CUDA)
        add_executable(test_cuda_core test/test_cuda_core.cpp)
        target_link_libraries(test_cuda_core PRIVATE autograd::autograd)
        target_include_directories(test_cuda_core PRIVATE test)
        add_test(NAME test_cuda_core COMMAND test_cuda_core)

        if(_autograd_cuda_value_v1)
            add_executable(test_cuda_conv2d_value_v1 test/test_cuda_conv2d_value_v1.cpp)
            target_link_libraries(test_cuda_conv2d_value_v1 PRIVATE
                autograd::autograd CUDA::cudart ${CMAKE_DL_LIBS})
            add_test(NAME test_cuda_conv2d_value_v1_host COMMAND test_cuda_conv2d_value_v1
                host $<TARGET_FILE:autograd>)
            set_tests_properties(test_cuda_conv2d_value_v1_host PROPERTIES
                ENVIRONMENT "CUDA_VISIBLE_DEVICES=" TIMEOUT 15)
            add_test(NAME test_cuda_conv2d_value_v1_device COMMAND test_cuda_conv2d_value_v1
                device $<TARGET_FILE:autograd>)
            set_tests_properties(test_cuda_conv2d_value_v1_device PROPERTIES TIMEOUT 120)
        endif()

        add_executable(test_cuda_fft test/test_cuda_fft.cpp)
        target_link_libraries(test_cuda_fft PRIVATE autograd::autograd)
        target_include_directories(test_cuda_fft PRIVATE test)
        add_test(NAME test_cuda_fft COMMAND test_cuda_fft)

        add_executable(test_cuda_tensor test/test_cuda_tensor.cpp)
        target_link_libraries(test_cuda_tensor PRIVATE autograd::autograd)
        target_include_directories(test_cuda_tensor PRIVATE test)
        add_test(NAME test_cuda_tensor COMMAND test_cuda_tensor)
    endif()

    foreach(_target test_tensor test_oop_conv test_oop_fft)
        target_compile_definitions(${_target} PRIVATE
            AUTOGRAD_TEST_CUDA_ENABLED=${_autograd_test_cuda_enabled})
    endforeach()
    if(AUTOGRAD_USE_CUDA)
        foreach(_target test_cuda_tensor test_cuda_core test_cuda_fft)
            target_link_libraries(${_target} PRIVATE CUDA::cudart)
        endforeach()
    endif()

    if(AUTOGRAD_BUILD_ADVANCED_OPS)
        add_executable(test_extensions test/test_extensions.cpp)
        target_link_libraries(test_extensions PRIVATE autograd::autograd)
        target_include_directories(test_extensions PRIVATE test)
        add_test(NAME test_extensions COMMAND test_extensions)

        add_executable(test_diffusion test/test_diffusion.cpp)
        target_link_libraries(test_diffusion PRIVATE autograd::autograd)
        target_include_directories(test_diffusion PRIVATE test)
        add_test(NAME test_diffusion COMMAND test_diffusion)

        add_executable(test_smoke test/test_smoke.cpp)
        target_link_libraries(test_smoke PRIVATE autograd::autograd)
        target_include_directories(test_smoke PRIVATE test)
        add_test(NAME test_smoke COMMAND test_smoke)
    endif()

    add_executable(test_api_freeze test/test_api_freeze.cpp)
    target_link_libraries(test_api_freeze PRIVATE autograd::autograd)
    add_test(NAME test_api_freeze COMMAND test_api_freeze)
endif()

# ----------------------------------------------------------------------------
# Examples (default OFF; consumer projects do not inherit them)
# ----------------------------------------------------------------------------
if(AUTOGRAD_BUILD_EXAMPLES)
    add_executable(linear_regression examples/linear_regression.cpp)
        target_link_libraries(linear_regression PRIVATE autograd::autograd)

    add_executable(mnist_classify_cpu examples/mnist_classify_cpu.cpp)
        target_link_libraries(mnist_classify_cpu PRIVATE autograd::autograd)
    target_compile_definitions(mnist_classify_cpu PRIVATE
        DATA_DIR_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/data")

    if(AUTOGRAD_USE_CUDA)
        add_executable(mnist_classify_gpu examples/mnist_classify_gpu.cpp)
            target_link_libraries(mnist_classify_gpu PRIVATE autograd::autograd)
        target_compile_definitions(mnist_classify_gpu PRIVATE
            DATA_DIR_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/data")
    endif()
endif()
