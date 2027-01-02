#pragma once

#include <vector>
#include <opencv2/core.hpp>

namespace stitch {
cv::Mat seamComposite(const std::vector<cv::Mat>& images, const std::vector<cv::Mat>& masks);

// M 把原图坐标送到画布。采样时反向查找，outMask 标记有效位置，黑色也可以是有效像素。
void warpBilinearSelf(const cv::Mat& src, const cv::Mat& M, int canvasW, int canvasH,
                      cv::Mat& outImg, cv::Mat& outMask);

void computeCanvasTransform(const std::vector<cv::Mat>& globalH,
                            const std::vector<cv::Size>& sizes,
                            int& outW, int& outH, cv::Mat& outT,
                            std::vector<std::vector<cv::Point2d>>& warpedQuads);

cv::Mat makeTranslation(double tx, double ty);

// 按输入顺序覆盖。outDrawCount 是 8 位单通道覆盖次数，本题五帧取值为 0 到 5。
void compositeOverwrite(const std::vector<cv::Mat>& warpedImgs,
                        const std::vector<cv::Mat>& warpedMasks,
                        cv::Mat& outCanvas, cv::Mat& outDrawCount);

void compositeFeather(const std::vector<cv::Mat>& srcImgs,
                      const std::vector<cv::Mat>& globalH,
                      const std::vector<cv::Size>& srcSizes,
                      int canvasW, int canvasH, const cv::Mat& T,
                      cv::Mat& outCanvas);

double overlapMeanAbsDiffGray(const cv::Mat& warpedA, const cv::Mat& maskA,
                              const cv::Mat& warpedB, const cv::Mat& maskB);

std::vector<double> horizontalScanlineGray(const cv::Mat& bgr, int y, int x0, int x1);

}  // namespace stitch
