cmake_minimum_required(VERSION 3.12 FATAL_ERROR)
project(LicensePlateCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES "native")

# Find OpenCV
find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS} include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# Define sources
set(SOURCES
    src/main.cpp
    src/cpu_pipeline.cpp
    src/utils.cpp
)

set(CUDA_SOURCES
    src/cuda_kernels.cu
)

# Add executable
add_executable(LicensePlateCUDA ${SOURCES} ${CUDA_SOURCES})

# Link OpenCV
target_link_libraries(LicensePlateCUDA ${OpenCV_LIBS})

# Set CUDA properties
set_target_properties(LicensePlateCUDA PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
