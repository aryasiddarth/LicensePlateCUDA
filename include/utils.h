#ifndef UTILS_H
#define UTILS_H

#include <string>

struct Image {
    unsigned char* data;
    int width;
    int height;
};

// Reads grayscale image, returns Image struct. User is responsible for freeing data if needed (if dynamically allocated)
Image read_image(const std::string& filepath);

// Writes grayscale image to file
void write_image(const std::string& filepath, const unsigned char* data, int width, int height);

// Compares two image buffers, prints match percentage
void compare_images(const unsigned char* cpu_img, const unsigned char* gpu_img, int width, int height);

#endif // UTILS_H
