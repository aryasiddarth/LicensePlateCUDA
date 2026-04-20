#ifndef CPU_PIPELINE_H
#define CPU_PIPELINE_H

void sobel_cpu(const unsigned char* input, unsigned char* output, int width, int height);
void threshold_cpu(const unsigned char* input, unsigned char* output, int width, int height, unsigned char threshold_val);
void dilation_cpu(const unsigned char* input, unsigned char* output, int width, int height);
void erosion_cpu(const unsigned char* input, unsigned char* output, int width, int height);

#endif // CPU_PIPELINE_H
