#pragma once
#include "convolution.h"
#include <string>

inline const std::string folder = "results/q1_1/";
struct Result {
    std::string mode;
    std::vector<Image> blur;
    Image gx, gy, mag;
    std::vector<double> directMs, sepMs;
};
void plot(const Image& src, const std::vector<Result>& data);

