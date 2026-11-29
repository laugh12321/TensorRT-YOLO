cmake_minimum_required(VERSION 3.25)
project(trt_alpha_bench_harness LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

set(TRT_ALPHA_ROOT "" CACHE PATH "TensorRT-Alpha source root")
set(TRT_ALPHA_BUILD "" CACHE PATH "TensorRT-Alpha build root")
set(TRT_PATH "" CACHE PATH "TensorRT installation root")

if(NOT TRT_ALPHA_ROOT OR NOT TRT_ALPHA_BUILD OR NOT TRT_PATH)
    message(FATAL_ERROR "TRT_ALPHA_ROOT, TRT_ALPHA_BUILD and TRT_PATH are required")
endif()

add_library(trt_alpha_core STATIC IMPORTED)
set_target_properties(trt_alpha_core PROPERTIES
    IMPORTED_LOCATION "${TRT_ALPHA_BUILD}/lib/Release/trt_alpha_core.lib"
    INTERFACE_INCLUDE_DIRECTORIES "${TRT_ALPHA_ROOT}/include"
)

set(TRT_LIB_DIR "${TRT_PATH}/lib")
set(TRT_LIBS)
foreach(_lib nvinfer_10 nvinfer_plugin_10 nvonnxparser_10)
    find_library(TRT_${_lib} NAMES ${_lib} HINTS "${TRT_LIB_DIR}" REQUIRED)
    list(APPEND TRT_LIBS "${TRT_${_lib}}")
endforeach()

add_executable(trt_alpha_bench trt_alpha_bench.cpp)
target_include_directories(trt_alpha_bench PRIVATE "${TRT_PATH}/include")
target_compile_definitions(trt_alpha_bench PRIVATE TRT_ALPHA_LOG_MIN_LEVEL=1)
target_link_libraries(trt_alpha_bench PRIVATE
    trt_alpha_core
    CUDA::cudart
    ${TRT_LIBS}
)
set_target_properties(trt_alpha_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
if(MSVC)
    target_compile_options(trt_alpha_bench PRIVATE /utf-8 /O2)
    # Static registration of models lives in separate objects; keep all of them.
    file(TO_NATIVE_PATH "${TRT_ALPHA_BUILD}/lib/Release/trt_alpha_core.lib" _alpha_core_native)
    target_link_options(trt_alpha_bench PRIVATE "/WHOLEARCHIVE:${_alpha_core_native}")
endif()
