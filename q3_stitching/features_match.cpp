#include "features_match.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace stitch {

std::string DetectorConfig::tag() const {
    if (name == "ORB") {
        return "ORB_n" + std::to_string(nfeatures);
    }
    std::string ct = std::to_string(contrastThreshold).substr(0, 4);
    return "SIFT_n" + std::to_string(nfeatures) + "_ct" + ct;
}

std::string joinPath(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    char last = a.back();
    if (last == '/' || last == '\\') return a + b;
    return a + "/" + b;
}

// 读入彩色原图并按长边等比缩放到目标尺寸；降采样采用 INTER_AREA 面积插值抑制摩尔纹混叠
cv::Mat loadAndResizeGrayBGR(const std::string& path, int targetLongSide, double& outScale) {
    cv::Mat src = cv::imread(path, cv::IMREAD_COLOR);
    CV_Assert(!src.empty());
    int longSide = std::max(src.cols, src.rows);
    double s = static_cast<double>(targetLongSide) / static_cast<double>(longSide);
    int nw = static_cast<int>(std::lround(src.cols * s));
    int nh = static_cast<int>(std::lround(src.rows * s));
    cv::Mat dst;
    cv::resize(src, dst, cv::Size(nw, nh), 0.0, 0.0, s < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);
    outScale = static_cast<double>(nw) / static_cast<double>(src.cols);
    return dst;
}

std::vector<cv::Mat> loadSequence(const std::string& dir,
                                  const std::vector<std::string>& fileNames,
                                  int targetLongSide,
                                  std::vector<double>& outScales,
                                  std::vector<cv::Size>& outOrigSizes) {
    std::vector<cv::Mat> out;
    outScales.clear();
    outOrigSizes.clear();
    for (const auto& fn : fileNames) {
        cv::Mat full = cv::imread(joinPath(dir, fn), cv::IMREAD_COLOR);
        CV_Assert(!full.empty());
        int longSide = std::max(full.cols, full.rows);
        double s = static_cast<double>(targetLongSide) / static_cast<double>(longSide);
        int nw = static_cast<int>(std::lround(full.cols * s));
        int nh = static_cast<int>(std::lround(full.rows * s));
        cv::Mat dst;
        cv::resize(full, dst, cv::Size(nw, nh), 0.0, 0.0, s < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);
        outOrigSizes.push_back(full.size());
        outScales.push_back(static_cast<double>(nw) / static_cast<double>(full.cols));
        out.push_back(dst);
    }
    return out;
}

bool isOrb(const DetectorConfig& cfg) { return cfg.name == "ORB"; }

static void computeGridUniformity(const std::vector<cv::KeyPoint>& kps, int w, int h,
                                  double& coverage, double& cvRatio) {
    const int G = 4;
    int cells[16] = {0};
    for (const auto& kp : kps) {
        int gx = std::min(G - 1, std::max(0, static_cast<int>(kp.pt.x * G / std::max(1, w))));
        int gy = std::min(G - 1, std::max(0, static_cast<int>(kp.pt.y * G / std::max(1, h))));
        cells[gy * G + gx] += 1;
    }
    int nonEmpty = 0;
    double mean = 0.0;
    for (int i = 0; i < 16; ++i) { if (cells[i] > 0) ++nonEmpty; mean += cells[i]; }
    mean /= 16.0;
    double var = 0.0;
    for (int i = 0; i < 16; ++i) { double d = cells[i] - mean; var += d * d; }
    var /= 16.0;
    coverage = nonEmpty / 16.0;
    cvRatio = mean > 1e-9 ? std::sqrt(var) / mean : 0.0;
}

FrameFeatures extractFeatures(const cv::Mat& img, const DetectorConfig& cfg, int timingRepeats) {
    FrameFeatures ff;
    cv::Ptr<cv::Feature2D> det;
    if (cfg.name == "ORB") {
        det = cv::ORB::create(cfg.nfeatures, static_cast<float>(cfg.scaleFactor), cfg.nlevels);
    } else {
        det = cv::SIFT::create(cfg.nfeatures, 3, cfg.contrastThreshold, 10.0, 1.6);
    }

    // 先做一次不计时预热，排除描述子静态表/线程池惰性初始化对首组计时的影响
    {
        std::vector<cv::KeyPoint> warmKp;
        cv::Mat warmDes;
        det->detectAndCompute(img, cv::noArray(), warmKp, warmDes, false);
    }
    double totalMs = 0.0;
    int repeats = std::max(1, timingRepeats);
    for (int r = 0; r < repeats; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        det->detectAndCompute(img, cv::noArray(), ff.keypoints, ff.descriptors, false);
        auto t1 = std::chrono::steady_clock::now();
        totalMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    ff.detectMs = totalMs / repeats;

    double sumSize = 0.0, sumResp = 0.0;
    for (const auto& kp : ff.keypoints) { sumSize += kp.size; sumResp += kp.response; }
    size_t n = ff.keypoints.size();
    ff.meanSize = n ? sumSize / n : 0.0;
    ff.meanResponse = n ? sumResp / n : 0.0;
    computeGridUniformity(ff.keypoints, img.cols, img.rows, ff.gridCoverage, ff.gridCV);
    return ff;
}

std::vector<MatchInfo> knnCandidates(const FrameFeatures& a, const FrameFeatures& b, bool orb) {
    std::vector<MatchInfo> out;
    if (a.descriptors.empty() || b.descriptors.empty()) return out;
    int norm = orb ? cv::NORM_HAMMING : cv::NORM_L2;
    cv::BFMatcher matcher(norm, false);
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(a.descriptors, b.descriptors, knn, 2);
    out.reserve(knn.size());
    for (const auto& v : knn) {
        if (v.size() < 2) continue;
        MatchInfo m;
        m.queryIdx = v[0].queryIdx;
        m.trainIdx = v[0].trainIdx;
        m.d1 = v[0].distance;
        m.d2 = v[1].distance;
        out.push_back(m);
    }
    return out;
}

std::vector<MatchInfo> coarseMatches(const std::vector<MatchInfo>& knn) {
    return knn;  // 方案 A 保留全部最近邻粗匹配
}

std::vector<MatchInfo> ratioFilter(const std::vector<MatchInfo>& knn, double r,
                                   bool crossCheck, const std::vector<MatchInfo>* reverseKnn) {
    std::vector<MatchInfo> out;
    out.reserve(knn.size());
    std::unordered_map<int, int> revBest;
    if (crossCheck && reverseKnn) {
        revBest.reserve(reverseKnn->size());
        for (const auto& m : *reverseKnn) revBest[m.queryIdx] = m.trainIdx;
    }
    for (const auto& m : knn) {
        // 两个候选都完全相同时无法区分，不能把 0/0 当作最佳匹配。
        if (m.d2 > 0 && m.d1 / m.d2 < r) {
            if (crossCheck && reverseKnn) {
                auto it = revBest.find(m.trainIdx);
                if (it == revBest.end() || it->second != m.queryIdx) continue;
            }
            out.push_back(m);
        }
    }
    return out;
}

void matchesToPoints(const std::vector<MatchInfo>& matches,
                     const std::vector<cv::KeyPoint>& kpA,
                     const std::vector<cv::KeyPoint>& kpB,
                     std::vector<cv::Point2d>& outA, std::vector<cv::Point2d>& outB) {
    outA.clear(); outB.clear();
    outA.reserve(matches.size()); outB.reserve(matches.size());
    for (const auto& m : matches) {
        outA.push_back(kpA[m.queryIdx].pt);
        outB.push_back(kpB[m.trainIdx].pt);
    }
}

cv::Mat officialFindHomographyRansac(const std::vector<cv::Point2d>& src,
                                     const std::vector<cv::Point2d>& dst,
                                     double thresholdPx, int maxIters, double confidence,
                                     std::vector<uchar>& outMask) {
    outMask.assign(src.size(), 0);
    if (src.size() < 4) return cv::Mat();
    std::vector<cv::Point2f> s32, d32;
    s32.reserve(src.size()); d32.reserve(dst.size());
    for (size_t i = 0; i < src.size(); ++i) {
        s32.emplace_back(static_cast<float>(src[i].x), static_cast<float>(src[i].y));
        d32.emplace_back(static_cast<float>(dst[i].x), static_cast<float>(dst[i].y));
    }
    cv::Mat mask;
    cv::Mat H = cv::findHomography(s32, d32, cv::RANSAC, thresholdPx, mask, maxIters, confidence);
    if (H.empty()) return H;
    H.convertTo(H, CV_64F);
    for (int i = 0; i < mask.rows; ++i) outMask[i] = mask.at<uchar>(i) ? 1 : 0;
    return H;
}

void officialWarpPerspectiveLinear(const cv::Mat& src, const cv::Mat& M, int canvasW, int canvasH,
                                   cv::Mat& outImg, cv::Mat& outMask) {
    cv::warpPerspective(src, outImg, M, cv::Size(canvasW, canvasH),
                        cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    cv::Mat srcMask(src.size(), CV_8UC1, cv::Scalar(255));
    cv::warpPerspective(srcMask, outMask, M, cv::Size(canvasW, canvasH),
                        cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
}

double psnrOfOverlap(const cv::Mat& a, const cv::Mat& ma, const cv::Mat& b, const cv::Mat& mb) {
    CV_Assert(ma.type() == CV_8UC1 && mb.type() == CV_8UC1);
    CV_Assert(a.type() == CV_8UC3 && b.type() == CV_8UC3 && a.size() == b.size());
    CV_Assert(ma.size() == a.size() && mb.size() == b.size());
    double mse = 0.0;
    long long cnt = 0;
    for (int y = 0; y < a.rows; ++y) {
        const uchar* m1 = ma.ptr<uchar>(y);
        const uchar* m2 = mb.ptr<uchar>(y);
        const cv::Vec3b* pa = a.ptr<cv::Vec3b>(y);
        const cv::Vec3b* pb = b.ptr<cv::Vec3b>(y);
        for (int x = 0; x < a.cols; ++x) {
            if (m1[x] && m2[x]) {
                for (int c = 0; c < 3; ++c) {
                    double d = static_cast<double>(pa[x][c]) - pb[x][c];
                    mse += d * d;
                    cnt += 1;
                }
            }
        }
    }
    if (cnt == 0) return 0.0;
    mse /= static_cast<double>(cnt);
    if (mse < 1e-12) return 999.0;
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}

double maeOfOverlap(const cv::Mat& a, const cv::Mat& ma, const cv::Mat& b, const cv::Mat& mb) {
    CV_Assert(ma.type() == CV_8UC1 && mb.type() == CV_8UC1);
    CV_Assert(a.type() == CV_8UC3 && b.type() == CV_8UC3 && a.size() == b.size());
    CV_Assert(ma.size() == a.size() && mb.size() == b.size());
    double mae = 0.0;
    long long cnt = 0;
    for (int y = 0; y < a.rows; ++y) {
        const uchar* m1 = ma.ptr<uchar>(y);
        const uchar* m2 = mb.ptr<uchar>(y);
        const cv::Vec3b* pa = a.ptr<cv::Vec3b>(y);
        const cv::Vec3b* pb = b.ptr<cv::Vec3b>(y);
        for (int x = 0; x < a.cols; ++x) {
            if (m1[x] && m2[x]) {
                for (int c = 0; c < 3; ++c) mae += std::abs(static_cast<double>(pa[x][c]) - pb[x][c]);
                cnt += 3;
            }
        }
    }
    return cnt > 0 ? mae / static_cast<double>(cnt) : 0.0;
}

std::vector<cv::Mat> chainToReference(const std::vector<cv::Mat>& Hnext, int refIdx) {
    const size_t n = Hnext.size() + 1;
    CV_Assert(refIdx >= 0 && size_t(refIdx) < n);
    // 注意 cv::Mat 是浅拷贝句柄，必须逐个独立分配，不能用一个 Mat 去填充 vector 后原地写
    std::vector<cv::Mat> G(n);
    for (size_t i = 0; i < n; ++i) G[i] = cv::Mat(cv::Mat::eye(3, 3, CV_64F));
    for (int i = refIdx - 1; i >= 0; --i) {
        G[i] = cv::Mat(G[i + 1] * Hnext[i]);
    }
    for (size_t i = static_cast<size_t>(refIdx + 1); i < n; ++i) {
        cv::Mat Hinv = invert3x3(Hnext[i - 1]);
        if (Hinv.empty()) Hinv = cv::Mat::eye(3, 3, CV_64F);  // 退化不可逆单应安全回退单位阵
        G[i] = cv::Mat(G[i - 1] * Hinv);
    }
    for (auto& m : G) {
        double s = m.at<double>(2, 2);
        if (std::isfinite(s) && std::abs(s) > 1e-12) m = cv::Mat(m / s);
        if (!cv::checkRange(m, true)) m = cv::Mat(cv::Mat::eye(3, 3, CV_64F));
    }
    return G;
}

}  // namespace stitch
