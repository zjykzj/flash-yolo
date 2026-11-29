cmake_minimum_required(VERSION 3.20)
project(onnx_pose CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)

# onnxruntime discovery: -DONNXRUNTIME_ROOT=... or the ONNXRUNTIME_ROOT env var
# (root of the official release tarball, containing include/ and lib/).
set(ONNXRUNTIME_ROOT "" CACHE PATH "onnxruntime release root (contains include/ and lib/)")
if(NOT ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
  set(ONNXRUNTIME_ROOT $ENV{ONNXRUNTIME_ROOT})
endif()
find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h HINTS ${ONNXRUNTIME_ROOT}/include ${ONNXRUNTIME_ROOT})
find_library(ORT_LIBRARY NAMES onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib ${ONNXRUNTIME_ROOT})

# Standalone build -> missing deps are a hard error. Aggregated (added via
# add_subdirectory by ../CMakeLists.txt) -> warn and skip this example.
set(_standalone ON)
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_standalone OFF)
endif()
if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY)
  if(_standalone)
    message(FATAL_ERROR "onnxruntime not found — pass -DONNXRUNTIME_ROOT=<dir> (release "
                        "tarball root, e.g. ~/onnxruntime-linux-x64-1.30.0)")
  else()
    message(WARNING "onnx_pose: onnxruntime not found, skipping")
    return()
  endif()
endif()

add_library(onnx_pose_glue STATIC src/onnx_engine.cpp)
target_include_directories(onnx_pose_glue PUBLIC src ${ORT_INCLUDE_DIR})
target_link_libraries(onnx_pose_glue PUBLIC ${OpenCV_LIBS} ${ORT_LIBRARY})

add_executable(onnx_pose src/main.cpp)
target_link_libraries(onnx_pose PRIVATE onnx_pose_glue)

# optimization flags come from CMAKE_BUILD_TYPE (Release is the default above);
# no explicit -O2 — it would override Release's -O3 on GCC.

enable_testing()
# unit tests: common.h logic only, links OpenCV (no onnxruntime needed at test time)
add_executable(onnx_pose_test_common tests/test_common.cpp)
target_include_directories(onnx_pose_test_common PRIVATE src)
target_link_libraries(onnx_pose_test_common PRIVATE ${OpenCV_LIBS})
add_test(NAME onnx_pose_unit COMMAND onnx_pose_test_common)

# integration smoke: env-gated, skipped (77) without a model
add_executable(onnx_pose_smoke_main tests/smoke_main.cpp)
target_link_libraries(onnx_pose_smoke_main PRIVATE onnx_pose_glue)

# run from the build tree without LD_LIBRARY_PATH (libonnxruntime lives outside system dirs)
get_filename_component(ORT_LIB_DIR ${ORT_LIBRARY} DIRECTORY)
set_target_properties(onnx_pose onnx_pose_smoke_main PROPERTIES BUILD_RPATH "${ORT_LIB_DIR}")
add_test(NAME onnx_pose_smoke COMMAND onnx_pose_smoke_main)
set_tests_properties(onnx_pose_smoke PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "SMOKE_OUT_DIR=${CMAKE_BINARY_DIR}")
