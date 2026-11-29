# examples — convenience aggregator: builds every example whose dependencies
# are present. Each subfolder is a complete standalone CMake project and can be
# built on its own (copy a folder out of this repo and `cmake -S . -B build`
# works unchanged); this file only ties them together with add_subdirectory.
cmake_minimum_required(VERSION 3.20)
project(flash_yolo_examples CXX)

enable_testing()  # aggregate the per-folder CTest suites into one run

add_subdirectory(onnx_det)
add_subdirectory(onnx_seg)
add_subdirectory(onnx_pose)
add_subdirectory(trt_det)
add_subdirectory(trt_seg)
add_subdirectory(trt_pose)
