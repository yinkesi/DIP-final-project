#pragma once
#include "core/convolution.h"
#include "core/fourier.h"
#include <string>
#include <vector>

// 1.1 同一种边界填充模式下的一组实验结果
struct ConvResult {
    std::string mode;
    std::vector<Image> blur;
    Image gx, gy, mag;
    std::vector<double> directMs, sepMs;
};

// 1.2 单张输入图的全套展示结果
struct ImageFreqResult {
    std::string name;            // 图上标题用的名字，如 "Lena"
    std::string fileTag;         // 单张频谱文件名前缀，如 "lena"
    cv::Mat orig8;               // 原图，CV_8UC1
    cv::Mat logMag8;             // 对数幅度谱图，CV_8UC1
    cv::Mat phase8;              // 相位谱图，CV_8UC1
    freq::ReconResult full;      // (a) 完整重建
    freq::ReconResult magOnly;   // (b) 仅幅度
    double magOnlyDispMax = 0.0; // (b) 显示拉伸上限（P99）
    freq::ReconResult phaseOnly; // (c) 仅相位
    double fullMaxErr = 0.0;     // (a) 浮点最大绝对误差
};

// 排版与保存函数：outDir 需以 '/' 结尾，只生成图像文件，不写 csv

// 保存 1.1 的平滑、边界、Sobel 与耗时图表到 outDir
void plotQ1_1(const Image& src, const std::vector<ConvResult>& data, const std::string& outDir);

// 保存 1.2 的频谱、四组重建与幅相交换对比图到 outDir
void plotQ1_2(const std::string& outDir,
              const ImageFreqResult& lena,
              const ImageFreqResult& caman,
              const freq::ReconResult& swapLC,
              const freq::ReconResult& swapCL);

// 三种卷积方式在一种 (边界, 核尺寸) 下的精度与耗时记录
struct ConvCompareRow {
    std::string borderName;  // "Zero" 或 "Replicate"
    int k = 0;
    double sigma = 0.0;
    double directMs = 0.0, sepMs = 0.0, freqMs = 0.0;
    double maxAbsSep = 0.0, rmseSep = 0.0;    // 直接卷积 vs 可分离卷积
    double maxAbsFreq = 0.0, rmseFreq = 0.0;  // 直接卷积 vs 频域卷积
    int fftRows = 0, fftCols = 0;             // 频域卷积实际补零后的 DFT 尺寸
};

// 同一 (边界, K=31) 下三种方式的输出图像，用于误差分布可视化
struct ConvTriple {
    Image direct, sep, freq;
};

// 保存空域直接 / 可分离 / 频域卷积的等价性差值图与耗时曲线到 outDir
void plotQ1ConvCompare(const std::string& outDir,
                       const Image& src,
                       double sigma31,
                       const ConvTriple& zero31,
                       const ConvTriple& rep31,
                       const std::vector<ConvCompareRow>& rows);
