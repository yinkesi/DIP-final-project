#include "../q1_conv_freq/core/convolution.h"
#include "../q1_conv_freq/core/fourier.h"
#include <cmath>
#include <iostream>
#include <numeric>

int main() try {
    const Kernel g = gaussianKernel(5, 1.0);
    CV_Assert(g.size() == 5 && g[0] == g[4] && g[1] == g[3] && g[2] > g[1]);
    CV_Assert(std::abs(std::accumulate(g.begin(), g.end(), 0.0) - 1) < 1e-12);

    // 常量图能区分边界规则。补零时角点只保留核的右下部分。
    Image flat(9, 11, 1.0);
    Image kernel = outerProduct(g, g);
    CV_Assert(cv::norm(convolution2D(flat, kernel, cv::BORDER_REPLICATE), flat, cv::NORM_INF) < 1e-12);
    double half = g[2] + g[3] + g[4];
    CV_Assert(std::abs(convolution2D(flat, kernel, cv::BORDER_CONSTANT)(0,0) - half*half) < 1e-12);

    // 对称高斯核无法暴露卷积核翻转错误。用非对称矩形核检查冲激响应和裁切位置。
    const Kernel v{1, 2, -3}, h{4, 0, 2, 1, -1};
    Image k = outerProduct(v, h), pulse(9, 11, 0.0);
    pulse(4,5) = 1;
    Image expected(pulse.size(), 0.0);
    k.copyTo(expected(cv::Rect(3, 3, 5, 3)));
    CV_Assert(cv::norm(convolution2D(pulse, k, cv::BORDER_CONSTANT), expected, cv::NORM_INF) == 0);
    pulse(0,0) = 2;
    for (int border : {cv::BORDER_CONSTANT, cv::BORDER_REPLICATE}) {
        Image direct = convolution2D(pulse, k, border);
        CV_Assert(cv::norm(direct, separableConvolution(pulse, v, h, border), cv::NORM_INF) < 1e-12);
        CV_Assert(cv::norm(direct, freq::convolveFreq(pulse, k, border), cv::NORM_INF) < 1e-9);
    }
    std::cout << "[PASS] Q1 kernels, borders, orientation and FFT convolution\n";

    cv::Mat1b src(8, 12, uchar(7));
    auto dc = freq::centeredDft(src);
    CV_Assert(std::abs(dc.mag.at<double>(4,6) - 7*8*12) < 1e-9);
    src(2,9) = 239;
    auto spec = freq::centeredDft(src);
    auto result = freq::reconstruct(spec.mag, spec.phase);
    Image original;
    src.convertTo(original, CV_64F);
    CV_Assert(cv::norm(result.image, original, cv::NORM_INF) < 1e-9);
    CV_Assert(result.maxImagResidual < 1e-9);
    std::cout << "[PASS] Q1 centered DC and complex round trip\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
