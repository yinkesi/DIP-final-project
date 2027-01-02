#pragma once
#include "../../q1_conv_freq/core/convolution.h"

namespace edge {
struct Gradient {
    Image magnitude, angle;  // 方向以弧度表示，x 向右、y 向下。
};

struct Result {
    Image nms;
    cv::Mat1b labels, edges;  // labels 为 0/128/255，连接后的 edges 只有 0/255。
};

constexpr uchar Weak = 128, Strong = 255;
Image gaussianSmooth(const Image& src, int k, double sigma);
Gradient sobelGradient(const Image& smooth);
Image nonMaxSuppression(const Gradient& grad, bool interpolate);
cv::Mat1b doubleThreshold(const Image& nms, double low, double high);
cv::Mat1b hysteresisBFS(const cv::Mat1b& labels);
Result detect(const Gradient& grad, double low, double high, bool interpolate);
}
