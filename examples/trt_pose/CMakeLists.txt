cmake_minimum_required(VERSION 3.20)
project(trt_pose CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)
find_package(CUDAToolkit REQUIRED)  # cudaMalloc/cudaMemcpy only (cudart)

# TensorRT discovery: -DTRT_ROOT=... or the TRT_ROOT / TENSORRT_ROOT env vars
# (root containing include/ and lib/); system installs are probed as fallback.
set(TRT_ROOT "" CACHE PATH "TensorRT root (contains include/ and lib/)")
if(NOT TRT_ROOT AND DEFINED ENV{TRT_ROOT})
  set(TRT_ROOT $ENV{TRT_ROOT})
elseif(NOT TRT_ROOT AND DEFINED ENV{TENSORRT_ROOT})
  set(TRT_ROOT $ENV{TENSORRT_ROOT})
endif()
find_path(TRT_INCLUDE_DIR NvInfer.h
  HINTS ${TRT_ROOT}/include ${TRT_ROOT} /usr/include/x86_64-linux-gnu)
find_library(TRT_LIBRARY NAMES nvinfer
  HINTS ${TRT_ROOT}/lib ${TRT_ROOT} /usr/lib/x86_64-linux-gnu)

# Standalone build -> missing deps are a hard error. Aggregated (added via
# add_subdirectory by ../CMakeLists.txt) -> warn and skip this example.
set(_standalone ON)
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_standalone OFF)
endif()
if(NOT TRT_INCLUDE_DIR OR NOT TRT_LIBRARY)
  if(_standalone)
    message(FATAL_ERROR "TensorRT not found — pass -DTRT_ROOT=<dir> (root containing "
                        "include/NvInfer.h and lib/libnvinfer.so)")
  else()
    message(WARNING "trt_pose: TensorRT not found, skipping")
    return()
  endif()
endif()

add_library(trt_pose_glue STATIC src/trt_engine.cpp)
target_include_directories(trt_pose_glue PUBLIC src ${TRT_INCLUDE_DIR})
target_link_libraries(trt_pose_glue PUBLIC ${OpenCV_LIBS} CUDA::cudart ${TRT_LIBRARY})

add_executable(trt_pose src/main.cpp)
target_link_libraries(trt_pose PRIVATE trt_pose_glue)

enable_testing()
# unit tests: common.h/fp16.h logic only, links OpenCV (no CUDA driver needed)
add_executable(trt_pose_test_common tests/test_common.cpp)
target_include_directories(trt_pose_test_common PRIVATE src)
target_link_libraries(trt_pose_test_common PRIVATE ${OpenCV_LIBS})
add_test(NAME trt_pose_unit COMMAND trt_pose_test_common)

# integration smoke: env-gated, skipped (77) without a model
add_executable(trt_pose_smoke_main tests/smoke_main.cpp)
target_link_libraries(trt_pose_smoke_main PRIVATE trt_pose_glue)

# run from the build tree without LD_LIBRARY_PATH
get_filename_component(TRT_LIB_DIR ${TRT_LIBRARY} DIRECTORY)
set_target_properties(trt_pose trt_pose_smoke_main PROPERTIES
  BUILD_RPATH "${TRT_LIB_DIR};${CUDAToolkit_LIBRARY_DIR}")

add_test(NAME trt_pose_smoke COMMAND trt_pose_smoke_main)
set_tests_properties(trt_pose_smoke PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "SMOKE_OUT_DIR=${CMAKE_BINARY_DIR}")
