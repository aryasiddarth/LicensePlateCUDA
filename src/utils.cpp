#include "utils.h"
#include <opencv2/opencv.hpp>
#include <iostream>

Image read_image(const std::string& filepath) {
    cv::Mat mat = cv::imread(filepath, cv::IMREAD_GRAYSCALE);
    if (mat.empty()) {
        std::cerr << "Failed to read image: " << filepath << std::endl;
        return {nullptr, 0, 0};
    }
    
    Image img;
    img.width = mat.cols;
    img.height = mat.rows;
    size_t size = img.width * img.height;
    
    img.data = new unsigned char[size];
    std::memcpy(img.data, mat.data, size);
    
    return img;
}

void write_image(const std::string& filepath, const unsigned char* data, int width, int height) {
    cv::Mat mat(height, width, CV_8UC1, (void*)data);
    cv::imwrite(filepath, mat);
}

void compare_images(const unsigned char* cpu_img, const unsigned char* gpu_img, int width, int height) {
    int mismatches = 0;
    int size = width * height;
    for (int i = 0; i < size; i++) {
        if (cpu_img[i] != gpu_img[i]) {
            mismatches++;
        }
    }
    
    double match_percentage = 100.0 * (size - mismatches) / size;
    std::cout << "Mismatches: " << mismatches << " / " << size << std::endl;
    std::cout << "Match Percentage: " << match_percentage << "%" << std::endl;
}
