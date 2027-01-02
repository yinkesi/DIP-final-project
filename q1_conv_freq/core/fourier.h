#pragma once
#include <opencv2/core.hpp>

// 第一题频域核心函数声明：中心化 DFT、幅度相位拆解与重建、显示映射、频域卷积
namespace freq {

// 一组中心化频谱拆出的两个矩阵（尺寸与原图相同，类型均为 CV_64F）
struct Spectrum {
    cv::Mat mag;    // 幅度谱 |F(u,v)| = sqrt(R^2 + I^2)
    cv::Mat phase;  // 相位谱 atan2(I, R)，单位弧度，范围 (-pi, pi]
};

// 一次逆变换重建的结果：浮点原图 + 顺带统计好的量（供写图注和 CSV 直接使用）
struct ReconResult {
    cv::Mat image;                // 还原中心化后的浮点空域图像，CV_64F
    double minVal = 0.0;          // 原始浮点最小值
    double maxVal = 0.0;          // 原始浮点最大值
    double meanVal = 0.0;         // 原始浮点均值
    double maxImagResidual = 0.0; // 逆变换虚部的最大绝对值（检验共轭对称性）
};

// 生成棋盘格 (-1)^(x+y) 矩阵（x 为列号，y 为行号），元素为 +1 或 -1
cv::Mat checkerSign(int rows, int cols);

// 中心化二维 DFT：先乘 (-1)^(x+y) 把直流分量移到正中心，再调 cv::dft，最后拆出幅度与相位
Spectrum centeredDft(const cv::Mat& gray8u);

// 频谱显示用：算 ln(1+|F|) 压缩动态范围，再按最小最大值映射到 [0,255] 灰度图
// logMin、logMax 为引用输出参数，用来把原始对数上下限带回给调用者记表
cv::Mat logMagnitudeToU8(const cv::Mat& mag, double& logMin, double& logMax);

// 相位谱显示用：把弧度 [-pi, pi] 线性映射到灰度 [0,255]
cv::Mat phaseToU8(const cv::Mat& phase);

// 逆变换重建：输入任意一对幅度矩阵 mag 和相位矩阵 phase，按 A*cos(phi) + j*A*sin(phi) 合成复数频谱，
// 做 idft 并还原中心化。四组实验 (a)(b)(c)(d) 均通过传不同的 mag/phase 组合复用此函数。
ReconResult reconstruct(const cv::Mat& mag, const cv::Mat& phase);

// 线性拉伸显示：把 [minVal, maxVal] 映射到 [0,255]，超出范围的像素截断为 0 或 255
cv::Mat minMaxToU8(const cv::Mat& src, double minVal, double maxVal);

// 求 CV_64F 矩阵的第 q 分位数（q 取 0~1，例如 q=0.99 表示 99% 的像素不超过该值，即 P99）
double percentile(const cv::Mat& src, double q);

// 频域线性卷积：用 DFT 频谱相乘再 IDFT 实现卷积（卷积定理）。
// srcF 为 CV_64F 输入图，kernel 为 CV_64F 二维核，border 取 cv::BORDER_CONSTANT（补零）或 cv::BORDER_REPLICATE（边缘复制）。
// 内部先外扩边界再补零至线性卷积长度以防循环混叠，输出尺寸与 srcF 相同且与空域卷积逐像素对应。
cv::Mat convolveFreq(const cv::Mat& srcF, const cv::Mat& kernel, int border);

}
