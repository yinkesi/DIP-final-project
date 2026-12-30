#include "convolution.h"
#include <opencv2/imgproc.hpp>
#include <iostream>

int main() {
    Image impulse(7, 9, 0.0), k(3, 5);
    impulse(3, 4) = 1;
    for (int i = 0; i < 15; ++i) k(i/5, i%5) = i;
    auto output = direct(impulse, k, cv::BORDER_CONSTANT);
    CV_Assert(cv::norm(output(cv::Rect(2, 2, 5, 3)), k, cv::NORM_INF) == 0);

    Image ramp(9, 13);
    for (int y = 0; y < ramp.rows; ++y)
        for (int x = 0; x < ramp.cols; ++x)
            ramp(y, x) = x + 2 * y;
    CV_Assert(separable(ramp, smooth, diff, cv::BORDER_REPLICATE)(4, 4) == 8);
    CV_Assert(separable(ramp, diff, smooth, cv::BORDER_REPLICATE)(4, 4) == 16);

    Image flat(5, 7, 9.0);
    Kernel avg(3, 1.0/3);
    CV_Assert(separable(flat, avg, avg, cv::BORDER_CONSTANT)(0, 0) == 4);
    CV_Assert(separable(flat, avg, avg, cv::BORDER_REPLICATE)(0, 0) == 9);

    Image src(40, 53);
    cv::RNG(42).fill(src, cv::RNG::UNIFORM, 0, 255);
    for (int border : {cv::BORDER_CONSTANT, cv::BORDER_REPLICATE}) {
        auto check = [&](const Kernel& v, const Kernel& u) {
            Image kernel = outer(v, u), flipped, ref;
            cv::flip(kernel, flipped, -1);
            cv::filter2D(src, ref, -1, flipped, {-1, -1}, 0, border);
            CV_Assert(cv::norm(direct(src, kernel, border), ref, cv::NORM_INF) < 1e-9);
            CV_Assert(cv::norm(separable(src, v, u, border), ref, cv::NORM_INF) < 1e-9);
        };
        for (int size : {5, 15, 31}) {
            Kernel g = gaussian(size);
            CV_Assert(std::abs(cv::sum(outer(g, g))[0] - 1) < 1e-12);
            check(g, g);
        }
        check(smooth, diff);
        check(diff, smooth);
    }
    std::cout << "Impulse, ramp, border and OpenCV checks passed.\n";
}

