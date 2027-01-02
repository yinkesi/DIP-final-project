#pragma once

#include <string>
#include <vector>
#include <opencv2/core.hpp>

#include "core/homography.h"
#include "features_match.h"

namespace stitch {

struct PairVisData {
    std::string pairLabel;
    std::string fileStem;
    cv::Mat imgA, imgB;
    std::vector<cv::KeyPoint> kpA, kpB;
    std::vector<MatchInfo> coarse;
    std::vector<MatchInfo> refined;
    HomographyEstimate ransac;
    std::vector<int> coarseMismatchIdx;
};

void saveImage(const std::string& path, const cv::Mat& img);

void plotInputSequence(const std::string& dir, const std::vector<cv::Mat>& imgs,
                       const std::vector<std::string>& names,
                       const std::vector<cv::Size>& origSizes,
                       const std::vector<double>& overlapsIouNext);

void plotKeypoints(const std::string& dir, const std::vector<cv::Mat>& imgs,
                   const std::vector<std::vector<cv::KeyPoint>>& kps,
                   const std::vector<std::string>& labels);

void plotKeypointsComparison(const std::string& path, const cv::Mat& img,
                             const std::vector<cv::KeyPoint>& kpA, const std::string& labelA,
                             const std::vector<cv::KeyPoint>& kpB, const std::string& labelB);

void plotMatchesSuite(const std::string& dir, const std::vector<PairVisData>& pairs, double finalRatio);

void plotRatioSampleCompare(const std::string& path, const PairVisData& p,
                            const std::vector<double>& ratios,
                            const std::vector<std::vector<MatchInfo>>& matchesPerR);

void plotOutlierRobustness(const std::string& dir, const cv::Mat& imgDst,
                          const std::string& pairTitle,
                          const std::vector<cv::Point2d>& quadLS,
                          const std::vector<cv::Point2d>& quad4pt,
                          const std::vector<cv::Point2d>& quadRansac,
                          const std::vector<cv::Point2d>& quadCv,
                          double errAllLS, double errInlierRansac,
                          const cv::Mat& lsStitchFull, const cv::Mat& ransacStitchFull,
                          const cv::Rect& stitchZoomBox,
                          const std::vector<std::vector<cv::Point2d>>& allPairQuadsLs,
                          const std::vector<std::vector<cv::Point2d>>& allPairQuadsR,
                          const std::vector<std::string>& allPairNames,
                          const std::vector<cv::Mat>& allPairDstImgs);

void plotBaselineBoxes(const std::string& path,
                       const std::vector<std::vector<std::vector<cv::Point2d>>>& quadsPerRef,
                       const std::vector<cv::Size>& canvasSizes,
                       const std::vector<std::string>& refTitles);

void plotSeamAnalysis(const std::string& dir, const cv::Mat& panoOverwrite,
                      const cv::Mat& panoFeather,
                      const std::vector<cv::Rect>& seamBoxes,
                      const std::vector<std::string>& seamLabels,
                      const std::vector<double>& seamMads,
                      const std::vector<double>& profileOverwrite,
                      const std::vector<double>& profileFeather,
                      int scanX0, int scanY);

void plotWarpComparison(const std::string& dir, const cv::Mat& selfPano, const cv::Mat& selfMask,
                        const cv::Mat& cvPano, const cv::Mat& cvMask,
                        double maeVal, double psnrVal, const cv::Rect& zoomBox);

void plotOrderDebug(const std::string& trialsDir,
                    const cv::Mat& wrongPano, const cv::Mat& rightPano,
                    const std::string& wrongInfo, const std::string& rightInfo,
                    const std::vector<std::vector<double>>& inlierMatrix,
                    const std::vector<std::vector<double>>& ratioMatrix,
                    const std::vector<std::string>& labels);

void plotRatioCurve(const std::string& path, const std::vector<double>& rVals,
                    const std::vector<double>& meanGood, const std::vector<double>& meanInliers,
                    const std::vector<double>& meanInlierRatio);

void plotRansacThresholdCurve(const std::string& path, const std::vector<double>& thVals,
                              const std::vector<double>& meanInliers,
                              const std::vector<double>& meanInlierRatio,
                              const std::vector<double>& meanReprojErr);

void plotScaleTrials(const std::string& path, const std::vector<int>& longSides,
                     const std::vector<double>& meanKp, const std::vector<double>& meanInliers,
                     const std::vector<double>& detectMsTotal);

void plotPanoPairCompare(const std::string& path, const cv::Mat& panoA, const cv::Mat& maskA,
                         const cv::Mat& panoB, const cv::Mat& maskB, const std::string& titleA,
                         const std::string& titleB, double maeVal, double psnrVal, const cv::Rect& zoomBox);

void plotPanoramaComparison(const std::string& path,
                            const std::vector<cv::Mat>& panos,
                            const std::vector<std::string>& titles,
                            const std::vector<std::string>& subtitles);

}  // namespace stitch
