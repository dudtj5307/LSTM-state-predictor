cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(state_prediction)

set(CMAKE_PREFIX_PATH "${CMAKE_PREFIX_PATH};C:/libtorch")

find_package(Torch QUIET)
if(NOT Torch_FOUND)
  message(FATAL_ERROR "Torch 라이브러리를 찾을 수 없습니다. CMAKE_PREFIX_PATH를 확인하세요.")
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# 1. DLL/라이브러리 타겟 (이름: state_prediction)
add_library(state_prediction SHARED state_prediction.cpp CircularBuffer.cpp)
target_link_libraries(state_prediction "${TORCH_LIBRARIES}")
set_property(TARGET state_prediction PROPERTY CXX_STANDARD 17)

# 2. EXE 타겟 (이름: test_state_prediction, 원하는 이름으로 변경 가능)
add_executable(test_state_prediction state_prediction.cpp CircularBuffer.cpp)
target_link_libraries(test_state_prediction state_prediction "${TORCH_LIBRARIES}")
set_property(TARGET test_state_prediction PROPERTY CXX_STANDARD 17)

# DLLs need to be copied to avoid Memory Errors according to https://github.com/pytorch/pytorch/issues/25457.
# Torch DLL 복사 (Windows 전용) 
if (MSVC)
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(TARGET state_prediction
                     POST_BUILD
                     COMMAND ${CMAKE_COMMAND} -E copy_if_different
                     ${TORCH_DLLS}
                     $<TARGET_FILE_DIR:state_prediction>)
endif (MSVC)

if (TORCH_CUDA_VERSION)
  message(STATUS "CUDA 지원 Torch: ${TORCH_CUDA_VERSION}")
else()
  message(STATUS "CPU 전용 Torch")
endif()