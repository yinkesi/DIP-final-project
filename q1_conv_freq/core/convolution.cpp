#include "convolution.h"
#include <cmath>

Kernel gaussianKernel(int k, double sigma) {
    CV_Assert(k >= 3 && k % 2 == 1);
    CV_Assert(sigma > 0);
    Kernel g(k);
    double sum = 0;
    for (int i = 0; i < k; ++i) {
        double x = i - k / 2;
        g[i] = std::exp(-x * x / (2 * sigma * sigma));
        sum += g[i];
    }
    for (double& value : g)
        value /= sum;
    return g;
}

Image outerProduct(const Kernel& vertical, const Kernel& horizontal) {
    Image kernel(vertical.size(), horizontal.size());
    for (int i = 0; i < kernel.rows; ++i)
        for (int j = 0; j < kernel.cols; ++j)
            kernel(i, j) = vertical[i] * horizontal[j];
    return kernel;
}

Image convolution2D(const Image& src, const Image& kernel, int border) {
    CV_Assert(kernel.rows % 2 == 1 && kernel.cols % 2 == 1);
    int ry = kernel.rows / 2, rx = kernel.cols / 2;
    Image padded, out(src.size());
    cv::copyMakeBorder(src, padded, ry, ry, rx, rx, border | cv::BORDER_ISOLATED);
    for (int y = 0; y < src.rows; ++y) {
        for (int x = 0; x < src.cols; ++x) {
            double sum = 0;
            for (int i = 0; i < kernel.rows; ++i) {
                const double* row = padded[y + i] + x;
                // 卷积要同时翻转核的两个方向。
                for (int j = 0; j < kernel.cols; ++j)
                    sum += row[j] * kernel(kernel.rows - 1 - i, kernel.cols - 1 - j);
            }
            out(y, x) = sum;
        }
    }
    return out;
}

Image separableConvolution(const Image& src, const Kernel& vertical, const Kernel& horizontal, int border) {
    int w = horizontal.size(), h = vertical.size();
    CV_Assert(w % 2 == 1 && h % 2 == 1);
    Image padded, temp(src.size()), out(src.size());
    cv::copyMakeBorder(src, padded, 0, 0, w/2, w/2, border | cv::BORDER_ISOLATED);
    for (int y = 0; y < src.rows; ++y) {
        for (int x = 0; x < src.cols; ++x) {
            double sum = 0;
            for (int j = 0; j < w; ++j)
                sum += padded(y, x + j) * horizontal[w - 1 - j];
            temp(y, x) = sum;
        }
    }

    cv::copyMakeBorder(temp, padded, h/2, h/2, 0, 0, border | cv::BORDER_ISOLATED);
    for (int y = 0; y < src.rows; ++y) {
        for (int x = 0; x < src.cols; ++x) {
            double sum = 0;
            for (int i = 0; i < h; ++i)
                sum += padded(y + i, x) * vertical[h - 1 - i];
            out(y, x) = sum;
        }
    }
    return out;
}
