#pragma once
#include "core/canny.h"
#include "core/operators.h"
#include <string>
#include <vector>

void plotQ2_1(const std::string& dir, const cv::Mat1b& src, const Image& smooth,
              const edge::Gradient& grad, const edge::Result& four, const edge::Result& interp);

void plotQ2_2(const std::string& dir, const std::string& tag, const cv::Mat1b& src,
              const Image& logImg, const edge::CompareParams& params,
              const edge::CompareResult& r, const std::vector<cv::Rect>& rois);

struct SigmaTrial {
    double sigma = 0, iou = 0, ratio = 0, meanOffset = 0, within2 = 0;
    int k = 0, edgePixels = 0, fp = 0, fn = 0, fragments = 0;
    cv::Mat1b edges;
};

struct StrategyTrial {
    double low = 0, high = 0;
    cv::Mat1b strongOnly, lowOnly, bfs;
    double iouStrong = 0, iouLow = 0, iouBfs = 0;
    double rStrong = 0, rLow = 0, rBfs = 0;
    int fpStrong = 0, fpLow = 0, fpBfs = 0, fnStrong = 0, fnLow = 0, fnBfs = 0;
};

void plotQ2_3(const std::string& dir, const cv::Mat1b& cleanSrc, const cv::Mat1b& cleanRef,
              const cv::Mat1b& src15, const std::vector<SigmaTrial>& s15,
              const cv::Mat1b& src30, const std::vector<SigmaTrial>& s30,
              const std::vector<StrategyTrial>& t15, const std::vector<StrategyTrial>& t30);
