#pragma once
#include <opencv2/core.hpp>
#include <vector>

using Image = cv::Mat1d;
using Kernel = std::vector<double>;

// Image 保存双精度灰度，Kernel 保存一维系数。二维核的行对应竖直方向，列对应水平方向。
// 两种卷积都返回与输入同尺寸的图，使用奇数长度的核，border 控制图外像素。
Kernel gaussianKernel(int k, double sigma);
Image outerProduct(const Kernel& vertical, const Kernel& horizontal);
Image convolution2D(const Image& src, const Image& kernel, int border);
Image separableConvolution(const Image& src, const Kernel& vertical, const Kernel& horizontal, int border);
