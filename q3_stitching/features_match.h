#pragma once

#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include "core/homography.h"

namespace stitch {

struct DetectorConfig {
    std::string name = "SIFT";
    int nfeatures = 3000;
    double contrastThreshold = 0.04;
    double scaleFactor = 1.2;
    int nlevels = 8;
    std::string tag() const;
};

struct FrameFeatures {
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    double detectMs = 0.0;
    double meanSize = 0.0;
    double meanResponse = 0.0;
    double gridCoverage = 0.0;
    double gridCV = 0.0;
};

std::string joinPath(const std::string& a, const std::string& b);

cv::Mat loadAndResizeGrayBGR(const std::string& path, int targetLongSide, double& outScale);

std::vector<cv::Mat> loadSequence(const std::string& dir,
                                  const std::vector<std::string>& fileNames,
                                  int targetLongSide,
                                  std::vector<double>& outScales,
                                  std::vector<cv::Size>& outOrigSizes);

FrameFeatures extractFeatures(const cv::Mat& img, const DetectorConfig& cfg, int timingRepeats = 3);

bool isOrb(const DetectorConfig& cfg);

// 使用 OpenCV BFMatcher 的 kNN(k=2) 求每个查询点的最近邻与次近邻距离（不直接产成品匹配，筛选逻辑自写）
std::vector<MatchInfo> knnCandidates(const FrameFeatures& a, const FrameFeatures& b, bool orb);

// 方案 A：基础粗匹配（保留全部最近邻，不做比值筛选）
std::vector<MatchInfo> coarseMatches(const std::vector<MatchInfo>& knn);

// 方案 B：自写 Lowe 比值测试 d1/d2 < r，可选叠加自写双向交叉验证
std::vector<MatchInfo> ratioFilter(const std::vector<MatchInfo>& knn, double r,
                                   bool crossCheck = false,
                                   const std::vector<MatchInfo>* reverseKnn = nullptr);

void matchesToPoints(const std::vector<MatchInfo>& matches,
                     const std::vector<cv::KeyPoint>& kpA,
                     const std::vector<cv::KeyPoint>& kpB,
                     std::vector<cv::Point2d>& outA, std::vector<cv::Point2d>& outB);

// OpenCV 官方基线（仅作对照组使用）
cv::Mat officialFindHomographyRansac(const std::vector<cv::Point2d>& src,
                                     const std::vector<cv::Point2d>& dst,
                                     double thresholdPx, int maxIters, double confidence,
                                     std::vector<uchar>& outMask);

void officialWarpPerspectiveLinear(const cv::Mat& src, const cv::Mat& M, int canvasW, int canvasH,
                                   cv::Mat& outImg, cv::Mat& outMask);

double psnrOfOverlap(const cv::Mat& a, const cv::Mat& ma, const cv::Mat& b, const cv::Mat& mb);
double maeOfOverlap(const cv::Mat& a, const cv::Mat& ma, const cv::Mat& b, const cv::Mat& mb);

// 链式单应合成：输入相邻对 H_{k+1 <- k}，指定中间基准下标 ref（0-based），返回各帧到基准的 G_i
std::vector<cv::Mat> chainToReference(const std::vector<cv::Mat>& Hnext, int refIdx);

}  // namespace stitch
