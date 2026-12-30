#include "plots.h"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

using Clock = std::chrono::steady_clock;
constexpr int repeats = 8;

int main() {
    cv::Mat input = cv::imread("data/q1/lena_512.png", cv::IMREAD_UNCHANGED);
    if (input.size() != cv::Size(512, 512) || input.type() != CV_8UC1) {
        std::cerr << "Run from the project root with the original lena_512.png.\n";
        return 1;
    }
    Image src;
    input.convertTo(src, CV_64F);
    std::ofstream raw(folder + "runs.csv"), summary(folder + "summary.csv");
    CV_Assert(raw && summary);
    raw << "mode,kernel,trial,direct_ms,separable_ms\n" << std::setprecision(12);
    summary << "mode,kernel,max_abs,rmse,direct_ms,separable_ms,speedup,theory\n"
            << std::setprecision(15);

    std::vector<Result> data;
    for (int border : {cv::BORDER_CONSTANT, cv::BORDER_REPLICATE}) {
        Result result;
        result.mode = border == cv::BORDER_CONSTANT ? "Zero" : "Replicate";
        auto run = [&](std::string name, const Kernel& v, const Kernel& u, int k) {
            Image kernel = outer(v, u);
            Image a = direct(src, kernel, border);
            Image b = separable(src, v, u, border);
            double error = cv::norm(a, b, cv::NORM_INF);
            double rmse = cv::norm(a, b, cv::NORM_L2) / std::sqrt(src.total());
            CV_Assert(error < 1e-9);
            double total[2] = {};
            for (int r = 0; r < repeats; ++r) {
                double ms[2];
                // 交替测量顺序，预热和误差计算不计时。
                for (int order = 0; order < 2; ++order) {
                    int i = (r + order) % 2;
                    auto start = Clock::now();
                    Image out = i == 0 ? direct(src, kernel, border)
                                       : separable(src, v, u, border);
                    ms[i] = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
                    total[i] += ms[i];
                }
                raw << result.mode << ',' << name << ',' << r+1 << ',' << ms[0] << ',' << ms[1] << '\n';
            }
            double d = total[0]/repeats, s = total[1]/repeats;
            summary << result.mode << ',' << name << ',' << error << ',' << rmse
                    << ',' << d << ',' << s << ',' << d/s << ',';
            if (k) {
                result.directMs.push_back(d);
                result.sepMs.push_back(s);
                summary << k/2.0;
            }
            summary << '\n';
            return a;
        };
        for (int k : {5, 15, 31}) {
            auto g = gaussian(k);
            result.blur.push_back(run(std::to_string(k), g, g, k));
        }
        result.gx = run("SobelX", smooth, diff, 0);
        result.gy = run("SobelY", diff, smooth, 0);
        cv::magnitude(result.gx, result.gy, result.mag);
        data.push_back(result);
    }
    plot(src, data);
    std::cout << "Saved results in " << folder << '\n';
}

