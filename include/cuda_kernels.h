#ifndef CUDA_KERNELS_H
#define CUDA_KERNELS_H

void run_sobel_cuda(const unsigned char* d_input, unsigned char* d_output, int width, int height, int block_size);
void run_threshold_cuda(const unsigned char* d_input, unsigned char* d_output, int width, int height, unsigned char threshold_val, int block_size);
void run_dilation_cuda(const unsigned char* d_input, unsigned char* d_output, int width, int height, int block_size);
void run_erosion_cuda(const unsigned char* d_input, unsigned char* d_output, int width, int height, int block_size);

#endif // CUDA_KERNELS_H
