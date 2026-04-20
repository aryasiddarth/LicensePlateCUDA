#include "cpu_pipeline.h"
#include <cmath>

void sobel_cpu(const unsigned char* input, unsigned char* output, int width, int height) {
    int Gx[3][3] = { {-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1} };
    int Gy[3][3] = { {1, 2, 1}, {0, 0, 0}, {-1, -2, -1} };

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
                output[y * width + x] = 0;
            } else {
                int sumX = 0;
                int sumY = 0;
                for (int i = -1; i <= 1; i++) {
                    for (int j = -1; j <= 1; j++) {
                        int pixel = input[(y + i) * width + (x + j)];
                        sumX += pixel * Gx[i + 1][j + 1];
                        sumY += pixel * Gy[i + 1][j + 1];
                    }
                }
                int magnitude = static_cast<int>(std::sqrt(sumX * sumX + sumY * sumY));
                if (magnitude > 255) magnitude = 255;
                if (magnitude < 0) magnitude = 0;
                output[y * width + x] = static_cast<unsigned char>(magnitude);
            }
        }
    }
}

void threshold_cpu(const unsigned char* input, unsigned char* output, int width, int height, unsigned char threshold_val) {
    for (int i = 0; i < width * height; i++) {
        output[i] = input[i] > threshold_val ? 255 : 0;
    }
}

void dilation_cpu(const unsigned char* input, unsigned char* output, int width, int height) {
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
                output[y * width + x] = input[y * width + x];
            } else {
                unsigned char max_val = 0;
                for (int i = -1; i <= 1; i++) {
                    for (int j = -1; j <= 1; j++) {
                        unsigned char pixel = input[(y + i) * width + (x + j)];
                        if (pixel > max_val) max_val = pixel;
                    }
                }
                output[y * width + x] = max_val;
            }
        }
    }
}

void erosion_cpu(const unsigned char* input, unsigned char* output, int width, int height) {
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
                output[y * width + x] = input[y * width + x];
            } else {
                unsigned char min_val = 255;
                for (int i = -1; i <= 1; i++) {
                    for (int j = -1; j <= 1; j++) {
                        unsigned char pixel = input[(y + i) * width + (x + j)];
                        if (pixel < min_val) min_val = pixel;
                    }
                }
                output[y * width + x] = min_val;
            }
        }
    }
}
