#pragma once
#include <opencv2/core.hpp>
#include <vector>

using Image = cv::Mat1d;
using Kernel = std::vector<double>;

Kernel gaussian(int k);
Image outer(const Kernel& vertical, const Kernel& horizontal);
Image direct(const Image& src, const Image& kernel, int border);
Image separable(const Image& src, const Kernel& vertical, const Kernel& horizontal, int border);

inline const Kernel smooth = {1, 2, 1};
inline const Kernel diff = {1, 0, -1};

