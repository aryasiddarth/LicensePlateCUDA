#include "cuda_kernels.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>

__global__ void sobel_kernel(const unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
        output[y * width + x] = 0;
        return;
    }

    int Gx[3][3] = { {-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1} };
    int Gy[3][3] = { {1, 2, 1}, {0, 0, 0}, {-1, -2, -1} };

    int sumX = 0;
    int sumY = 0;

    for (int i = -1; i <= 1; i++) {
        for (int j = -1; j <= 1; j++) {
            int pixel = input[(y + i) * width + (x + j)];
            sumX += pixel * Gx[i + 1][j + 1];
            sumY += pixel * Gy[i + 1][j + 1];
        }
    }

    int magnitude = (int)sqrtf(sumX * sumX + sumY * sumY);
    if (magnitude > 255) magnitude = 255;
    if (magnitude < 0) magnitude = 0;

    output[y * width + x] = (unsigned char)magnitude;
}

__global__ void threshold_kernel(const unsigned char* input, unsigned char* output, int width, int height, unsigned char threshold_val) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    output[idx] = input[idx] > threshold_val ? 255 : 0;
}

__global__ void dilation_kernel(const unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
        output[y * width + x] = input[y * width + x];
        return;
    }

    unsigned char max_val = 0;
    for (int i = -1; i <= 1; i++) {
        for (int j = -1; j <= 1; j++) {
            unsigned char pixel = input[(y + i) * width + (x + j)];
            if (pixel > max_val) max_val = pixel;
        }
    }
    output[y * width + x] = max_val;
}

__global__ void erosion_kernel(const unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
        output[y * width + x] = input[y * width + x];
        return;
    }

    unsigned char min_val = 255;
    for (int i = -1; i <= 1; i++) {
        for (int j = -1; j <= 1; j++) {
            unsigned char pixel = input[(y + i) * width + (x + j)];
            if (pixel < min_val) min_val = pixel;
        }
    }
    output[y * width + x] = min_val;
}

void run_sobel_cuda(const unsigned char* d_input, unsigned char* d_output, int width, int height, int block_size) {
    dim3 block(block_size, block_size);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    sobel_kernel<<<grid, block>>>(d_input, d_output, width, height);
}

void run_threshold_cuda(const unsigned char* d_input, unsigned char* d_output, int width, int height, unsigned char threshold_val, int block_size) {
    dim3 block(block_size, block_size);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    threshold_kernel<<<grid, block>>>(d_input, d_output, width, height, threshold_val);
}

void run_dilation_cuda(const unsigned char* d_input, unsigned char* d_output, int width, int height, int block_size) {
    dim3 block(block_size, block_size);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    dilation_kernel<<<grid, block>>>(d_input, d_output, width, height);
}

void run_erosion_cuda(const unsigned char* d_input, unsigned char* d_output, int width, int height, int block_size) {
    dim3 block(block_size, block_size);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    erosion_kernel<<<grid, block>>>(d_input, d_output, width, height);
}
