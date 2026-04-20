# CUDA-Accelerated License Plate Pre-processing Pipeline

This project implements an image processing pipeline targeted for license plate pre-processing. The pipeline consists of the following consecutive stages:
1. Sobel Edge Detection
2. Binary Thresholding
3. Morphological Dilation
4. Morphological Erosion

The processing is implemented on both the CPU (using sequential C++ code) and the GPU (using CUDA). 

## Dependencies
- CMake (>= 3.12)
- OpenCV
- CUDA Toolkit
- C++17 compliant compiler (GCC/MSVC)

## Build Instructions
1. Create a build directory: `mkdir build` and enter it: `cd build`
2. Run CMake: `cmake -G Ninja ..`
3. Build the project: `cmake --build . --config Release`

## How to Run
```bash
./LicensePlateCUDA ../images/input.png [block_size]
```
*(On Windows, the executable might be in `build\Release\LicensePlateCUDA.exe` or `build\Debug\LicensePlateCUDA.exe`)*

- `../images/input.png`: Path to the grayscale image. If a color image is provided, it will be loaded as grayscale automatically by OpenCV.
- `[block_size]`: Optional parameter to configure the block dimensions for CUDA (e.g., `16` for `16x16` blocks). Default is `16`.

## Output
- Intermediate outputs for the CPU pipeline are saved to the `output/` directory (`sobel_output.png`, `threshold_output.png`, `dilation_output.png`, `erosion_output.png`).
- Execution times for CPU and GPU variants are printed to the console, alongside the overall speedup factor.
- A pixel-wise correctness check compares the final CPU output against the GPU output, computing a match percentage.

## Approach
- **CPU**: Iterate row by row and column by column for each image stage.
- **GPU**: Assign each pixel to a single CUDA thread structured in a 2D grid and block configuration. Boundary pixels are handled carefully within each kernel. Minimal memory synchronization overhead is achieved by maintaining all intermediate buffers (`d_sobel`, `d_threshold`, etc.) on the GPU memory and sequentially chaining them without transferring them back to the host between stages.
