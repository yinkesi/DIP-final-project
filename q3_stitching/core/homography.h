#pragma once

#include <vector>
#include <opencv2/core.hpp>

namespace stitch {

struct MatchInfo {
    int queryIdx = -1;
    int trainIdx = -1;
    double d1 = 0.0;
    double d2 = 0.0;
};

struct HomographyEstimate {
    cv::Mat H;
    std::vector<uchar> inlierMask;
    int inliers = 0;
    double inlierRatio = 0.0;
    double meanReprojErr = 0.0;
    double medianReprojErr = 0.0;
    int iterationsRun = 0;
    bool degenerate = false;
};

cv::Point2d applyHomography(const cv::Mat& H, const cv::Point2d& p);
std::vector<cv::Point2d> applyHomography(const cv::Mat& H, const std::vector<cv::Point2d>& pts);
cv::Mat invert3x3(const cv::Mat& H);
cv::Mat invertSimilarity3x3(const cv::Mat& T);

cv::Mat computeNormalization(const std::vector<cv::Point2d>& pts);
std::vector<cv::Point2d> normalizePoints(const std::vector<cv::Point2d>& pts, const cv::Mat& T);

double smallestRightSingularVector(const cv::Mat& A, cv::Mat& vecOut);
void oneSidedJacobiSingularValues(const cv::Mat& A, std::vector<double>& svals);

cv::Mat solveDLTNormalized(const std::vector<cv::Point2d>& src, const std::vector<cv::Point2d>& dst);
cv::Mat refineHomographyLM(const std::vector<cv::Point2d>& src, const std::vector<cv::Point2d>& dst,
                           const cv::Mat& H0, int maxIters = 50);

double meanReprojError(const std::vector<cv::Point2d>& src, const std::vector<cv::Point2d>& dst,
                       const cv::Mat& H, const std::vector<uchar>* mask = nullptr);
double medianReprojError(const std::vector<cv::Point2d>& src, const std::vector<cv::Point2d>& dst,
                         const cv::Mat& H, const std::vector<uchar>* mask = nullptr);

HomographyEstimate estimateDLTLeastSquares(const std::vector<cv::Point2d>& src,
                                           const std::vector<cv::Point2d>& dst, bool lmRefine = false);
HomographyEstimate estimateFourPointDirect(const std::vector<cv::Point2d>& src,
                                           const std::vector<cv::Point2d>& dst);
HomographyEstimate estimateRansacSelf(const std::vector<cv::Point2d>& src,
                                      const std::vector<cv::Point2d>& dst,
                                      double thresholdPx, int maxIters = 5000,
                                      double confidence = 0.999, unsigned int seed = 42,
                                      bool lmRefine = true, bool adaptiveStop = true);

std::vector<cv::Point2d> imageCorners(int w, int h);
double polygonArea(const std::vector<cv::Point2d>& poly);
std::vector<cv::Point2d> intersectConvexPolygons(const std::vector<cv::Point2d>& subject,
                                                 const std::vector<cv::Point2d>& clipPoly);
bool isQuadSelfIntersectingOrFlipped(const std::vector<cv::Point2d>& quad, double referenceArea);

}  // namespace stitch
