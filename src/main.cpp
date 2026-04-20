#include "cpu_pipeline.h"
#include "cuda_kernels.h"
#include "utils.h"
#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image_path> [block_size]" << std::endl;
        return -1;
    }

    std::string image_path = argv[1];
    int block_size = 16;
    if (argc >= 3) {
        block_size = std::stoi(argv[2]);
    }

    // Load image
    Image img = read_image(image_path);
    if (img.data == nullptr) {
        return -1;
    }

    int width = img.width;
    int height = img.height;
    size_t size = width * height;

    std::cout << "Image Loaded: " << width << "x" << height << std::endl;
    std::cout << "Using CUDA Block Size: " << block_size << "x" << block_size << std::endl;

    // CPU allocations
    unsigned char* cpu_sobel = new unsigned char[size];
    unsigned char* cpu_threshold = new unsigned char[size];
    unsigned char* cpu_dilation = new unsigned char[size];
    unsigned char* cpu_erosion = new unsigned char[size];

    unsigned char threshold_val = 128; // Example threshold

    // CPU Pipeline
    auto cpu_start = std::chrono::high_resolution_clock::now();
    
    sobel_cpu(img.data, cpu_sobel, width, height);
    threshold_cpu(cpu_sobel, cpu_threshold, width, height, threshold_val);
    dilation_cpu(cpu_threshold, cpu_dilation, width, height);
    erosion_cpu(cpu_dilation, cpu_erosion, width, height);
    
    auto cpu_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> cpu_time = cpu_end - cpu_start;
    
    std::cout << "\nCPU Execution Time: " << cpu_time.count() << " ms" << std::endl;

    // Write CPU outputs (intermediate)
    write_image("output/sobel_output.png", cpu_sobel, width, height);
    write_image("output/threshold_output.png", cpu_threshold, width, height);
    write_image("output/dilation_output.png", cpu_dilation, width, height);
    write_image("output/erosion_output.png", cpu_erosion, width, height);

    // GPU allocations
    unsigned char *d_input, *d_sobel, *d_threshold, *d_dilation, *d_erosion;
    cudaMalloc(&d_input, size);
    cudaMalloc(&d_sobel, size);
    cudaMalloc(&d_threshold, size);
    cudaMalloc(&d_dilation, size);
    cudaMalloc(&d_erosion, size);

    // Copy to GPU
    cudaMemcpy(d_input, img.data, size, cudaMemcpyHostToDevice);

    // CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    
    run_sobel_cuda(d_input, d_sobel, width, height, block_size);
    run_threshold_cuda(d_sobel, d_threshold, width, height, threshold_val, block_size);
    run_dilation_cuda(d_threshold, d_dilation, width, height, block_size);
    run_erosion_cuda(d_dilation, d_erosion, width, height, block_size);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error (Launch): " << cudaGetErrorString(err) << std::endl;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error (Sync): " << cudaGetErrorString(err) << std::endl;
    }
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_time = 0;
    cudaEventElapsedTime(&gpu_time, start, stop);
    
    std::cout << "GPU Execution Time: " << gpu_time << " ms" << std::endl;

    // Calculate Speedup
    if (gpu_time > 0.0f) {
        std::cout << "Speedup Factor: " << cpu_time.count() / gpu_time << "x" << std::endl;
    } else {
        std::cout << "Speedup Factor: undefined (GPU time is 0)" << std::endl;
    }

    // Copy result back
    unsigned char* gpu_erosion = new unsigned char[size];
    err = cudaMemcpy(gpu_erosion, d_erosion, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error (Memcpy): " << cudaGetErrorString(err) << std::endl;
    }

    // Compare Outputs
    std::cout << "\nCorrectness Check (Erosion Output):" << std::endl;
    compare_images(cpu_erosion, gpu_erosion, width, height);

    // Cleanup
    delete[] img.data;
    delete[] cpu_sobel;
    delete[] cpu_threshold;
    delete[] cpu_dilation;
    delete[] cpu_erosion;
    delete[] gpu_erosion;

    cudaFree(d_input);
    cudaFree(d_sobel);
    cudaFree(d_threshold);
    cudaFree(d_dilation);
    cudaFree(d_erosion);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
