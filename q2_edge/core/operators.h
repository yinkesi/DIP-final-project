#pragma once
#include "canny.h"

namespace edge {
// 将幅值图按单阈值二值化（>= threshold 输出 255，否则 0）。
cv::Mat1b binaryAbove(const Image& mag, double threshold);

// 生成二维 LoG 核并与图像卷积；核均值强制置零，避免离散采样直流偏置干扰过零点。
Image laplacianOfGaussian(const Image& src, int k, double sigma);

// 自写过零点检测：检查四个无向相邻方向（右、下、右下、左下），异号且落差足够大即记一次；
// gateThreshold > 0 时要求局部一阶梯度幅值过门限，抑制平坦区域的微弱过零点。
cv::Mat1b zeroCrossing(const Image& logImg, double minDiff,
                      const Image& gradMag, double gateThreshold);

// 仅用于 2.2 官方对照组（2.1 自实现严禁调用）。l2gradient 控制 L1 或 L2 幅值。
cv::Mat1b officialCanny(const cv::Mat1b& src8, double low, double high, bool l2gradient);

struct Metrics {
    int edgePixels = 0;
    int fpPixels = 0, fnPixels = 0;  // 相对参考结果多检出与漏检的精确像素数
    double edgeRatio = 0, iou = 0, precision = 0, recall = 0;
    double precision1px = 0, recall1px = 0;  // 允许 1 像素邻域偏移时的精确率与召回率
    int smallFragments = 0;                  // 像素数不超过 fragmentMax 的八连通小碎块个数
};

// 以 ref 为参考统计边缘占比、IoU、精确率、召回率及微小孤立碎片数量。
Metrics compareEdges(const cv::Mat1b& edges, const cv::Mat1b& ref, int fragmentMax = 4);

struct CompareParams {
    int k = 7;
    double sigma = 1.0;
    double low = 50, high = 100;             // 自实现 Canny 与同参官方 Canny 共用阈值
    double sobelThreshold = 180;             // 一阶 Sobel 幅值单阈值
    int logK = 11;
    double logSigma = 1.5;
    double logMinDiff = 4.0, logGate = 60;   // LoG 过零点坡度差门限与梯度幅值门限
    double rawScale = 1.5;                   // 不做预平滑的官方 Canny 阈值放大倍数
};

struct CompareResult {
    cv::Mat1b sobel, logNoGate, logEdges, cannyFour, cannyInterp, selfU8In;
    cv::Mat1b cannyCv, cannyCvL1, cannyCvRaw;
};

struct OffsetStats {
    double meanOffsetPx = 0;    // 在 maxMatchPx 内找到检出边缘的基准边缘点，其平均距离（像素）
    double within2pxRatio = 0;  // 基准边缘点中最近检出边缘距离不超过 2 像素的比例
};

// 基于距离变换测量边缘空间定位偏移（用于 2.3 平滑尺度增大后的定位精度评价）。
OffsetStats measureOffset(const cv::Mat1b& detected, const cv::Mat1b& ref, double maxMatchPx = 3.0);
}
