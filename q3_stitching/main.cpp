#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <direct.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "features_match.h"
#include "plot_q3.h"
#include "core/homography.h"
#include "core/warp.h"

namespace {

using namespace stitch;

// ============ 最终定稿参数常量（经 trial0~4 试跑对比后选定，写死保证可复现）============
const std::vector<std::string> kFileNames = {"view1.jpg", "view2.jpg", "view3.jpg", "view4.jpg", "view5.jpg"};
const int kLongSide = 1000;              // 预处理长边目标尺寸（750 x 1000）
const int kSiftFeatures = 3000;          // SIFT 最大关键点数上限
const double kSiftContrast = 0.02;       // SIFT 对比度阈值（由 Trial 2 对比 0.06/0.04/0.02 后选定）
const double kFinalRatio = 0.75;         // 方案 B Lowe 比值测试阈值 r
const double kRansacThreshold = 3.0;     // RANSAC 重投影距离阈值（像素）
const int kRansacMaxIters = 5000;        // RANSAC 最大迭代次数上限
const double kRansacConfidence = 0.999;  // RANSAC 置信度（用于自适应提前终止公式）
const unsigned int kRansacSeed = 42;     // 固定抽样顺序，特征检测结果仍可能随库版本变化
const int kReferenceIndex = 2;           // 中间基准帧下标（0-based，第 3 张 view3.jpg）

void ensureDirMain(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        char ch = path[i] == '\\' ? '/' : path[i];
        cur.push_back(ch);
        if (ch == '/' || i + 1 == path.size()) {
            std::string dir = cur;
            while (!dir.empty() && dir.back() == '/') dir.pop_back();
            if (!dir.empty()) _mkdir(dir.c_str());
        }
    }
}

void writeCsv(const std::string& path, const std::string& header,
              const std::vector<std::string>& rows) {
    size_t pos = path.find_last_of("/\\");
    if (pos != std::string::npos) ensureDirMain(path.substr(0, pos));
    std::ofstream f(path, std::ios::out | std::ios::trunc);
    if (!f) {
        throw std::runtime_error("Cannot write CSV: " + path);
        return;
    }
    f << header << "\n";
    for (const auto& r : rows) f << r << "\n";
    if (!f.flush()) throw std::runtime_error("CSV write failed: " + path);
}

std::string fmt(double v, int prec = 6) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(prec) << v;
    return ss.str();
}

std::string csvInts(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) { if (i) s += ","; s += std::to_string(v[i]); }
    return s + "]";
}

// 在掩码重叠像素中，按 y 比例区间筛选后取中位位置，自动定位真实的接缝中心
cv::Point pickSeamCenter(const cv::Mat& mA, const cv::Mat& mB, double yLo, double yHi) {
    std::vector<int> xs, ys;
    int H = mA.rows, W = mA.cols;
    int yStart = std::max(0, static_cast<int>(yLo * H));
    int yEnd = std::min(H, static_cast<int>(yHi * H));
    for (int y = yStart; y < yEnd; ++y) {
        const uchar* a = mA.ptr<uchar>(y);
        const uchar* b = mB.ptr<uchar>(y);
        for (int x = 0; x < W; ++x) {
            if (a[x] && b[x]) { xs.push_back(x); ys.push_back(y); }
        }
    }
    if (xs.empty()) {
        for (int y = 0; y < H; ++y) {
            const uchar* a = mA.ptr<uchar>(y);
            const uchar* b = mB.ptr<uchar>(y);
            for (int x = 0; x < W; ++x) if (a[x] && b[x]) { xs.push_back(x); ys.push_back(y); }
        }
    }
    std::sort(xs.begin(), xs.end());
    std::sort(ys.begin(), ys.end());
    if (xs.empty()) return cv::Point(W / 2, H / 2);
    return cv::Point(xs[xs.size() / 2], ys[ys.size() / 2]);
}

double boxOverlapMad(const cv::Mat& a, const cv::Mat& ma, const cv::Mat& b, const cv::Mat& mb, cv::Rect box) {
    cv::Rect r = box & cv::Rect(0, 0, a.cols, a.rows);
    double sum = 0.0;
    long long cnt = 0;
    for (int y = r.y; y < r.y + r.height; ++y) {
        const uchar* m1 = ma.ptr<uchar>(y);
        const uchar* m2 = mb.ptr<uchar>(y);
        const cv::Vec3b* pa = a.ptr<cv::Vec3b>(y);
        const cv::Vec3b* pb = b.ptr<cv::Vec3b>(y);
        for (int x = r.x; x < r.x + r.width; ++x) {
            if (m1[x] && m2[x]) {
                double ga = 0.299 * pa[x][2] + 0.587 * pa[x][1] + 0.114 * pa[x][0];
                double gb = 0.299 * pb[x][2] + 0.587 * pb[x][1] + 0.114 * pb[x][0];
                sum += std::abs(ga - gb);
                ++cnt;
            }
        }
    }
    return cnt > 0 ? sum / static_cast<double>(cnt) : 0.0;
}

double quadHorizontalStretch(const std::vector<cv::Point2d>& q, double origW) {
    // 上边缘 (P1P2) 与下边缘 (P4P3) 投影长度均值除以原图宽度
    double top = std::hypot(q[1].x - q[0].x, q[1].y - q[0].y);
    double bot = std::hypot(q[2].x - q[3].x, q[2].y - q[3].y);
    return 0.5 * (top + bot) / origW;
}

HomographyEstimate wrapExternalH(const cv::Mat& H, const std::vector<cv::Point2d>& src,
                                 const std::vector<cv::Point2d>& dst,
                                 const std::vector<uchar>& mask, int iters) {
    HomographyEstimate r;
    r.H = H;
    r.inlierMask = mask;
    r.inliers = 0;
    for (uchar v : mask) if (v) ++r.inliers;
    r.inlierRatio = src.empty() ? 0.0 : static_cast<double>(r.inliers) / src.size();
    r.meanReprojErr = meanReprojError(src, dst, H, &mask);
    r.medianReprojErr = medianReprojError(src, dst, H, &mask);
    r.iterationsRun = iters;
    return r;
}

// 估计某图像序列相邻对、链式投影并直接覆盖拼接（同时返回画布与拼接参数统计）
struct SequenceRunSummary {
    double meanCoarse = 0, meanRefined = 0, meanInliers = 0, meanInlierRatio = 0, meanErr = 0;
    double minInliers = 0, totalDetectMs = 0;
    int canvasW = 0, canvasH = 0;
    cv::Mat pano;
    int degenerateLinks = 0;
    std::vector<HomographyEstimate> adjEst;
};

SequenceRunSummary runSequenceStitch(const std::vector<cv::Mat>& seq, const DetectorConfig& detCfg,
                                     double ratioVal, double rThresh,
                                     int refIdx, int maxIters = kRansacMaxIters) {
    SequenceRunSummary s;
    std::vector<FrameFeatures> ffs;
    for (const auto& im : seq) {
        FrameFeatures ff = extractFeatures(im, detCfg, 3);
        s.totalDetectMs += ff.detectMs;
        ffs.push_back(ff);
    }
    std::vector<cv::Mat> Hnext;
    s.minInliers = 1e9;
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
        auto knn = knnCandidates(ffs[i], ffs[i + 1], isOrb(detCfg));
        auto coarse = coarseMatches(knn);
        auto refined = ratioFilter(knn, ratioVal, false, nullptr);
        std::vector<cv::Point2d> pA, pB;
        matchesToPoints(refined, ffs[i].keypoints, ffs[i + 1].keypoints, pA, pB);
        auto est = estimateRansacSelf(pA, pB, rThresh, maxIters, kRansacConfidence, kRansacSeed, true, true);
        s.meanCoarse += coarse.size();
        s.meanRefined += refined.size();
        s.meanInliers += est.inliers;
        s.meanInlierRatio += est.inlierRatio;
        s.meanErr += est.meanReprojErr;
        s.minInliers = std::min(s.minInliers, static_cast<double>(est.inliers));
        s.adjEst.push_back(est);
        if (est.degenerate || est.H.rows != 3 || invert3x3(est.H).empty()) ++s.degenerateLinks;
        Hnext.push_back(est.H.rows == 3 && cv::checkRange(est.H, true) ? est.H.clone() : cv::Mat::eye(3, 3, CV_64F));
    }
    double np = static_cast<double>(seq.size() - 1);
    s.meanCoarse /= np; s.meanRefined /= np; s.meanInliers /= np;
    s.meanInlierRatio /= np; s.meanErr /= np;

    auto G = chainToReference(Hnext, refIdx);
    // 用相对参考帧有界裁剪的四角范围构造画布，保证即使错误序列的单应极端扭曲时参考帧仍可见且画布内存有界
    double minX = 1e300, minY = 1e300, maxX = -1e300, maxY = -1e300;
    for (size_t i = 0; i < seq.size(); ++i) {
        auto cs = imageCorners(seq[i].cols, seq[i].rows);
        auto q = applyHomography(G[i], cs);
        for (const auto& p : q) {
            double cx = std::max(-2600.0, std::min(4200.0, p.x));
            double cy = std::max(-1800.0, std::min(3000.0, p.y));
            minX = std::min(minX, cx); maxX = std::max(maxX, cx);
            minY = std::min(minY, cy); maxY = std::max(maxY, cy);
        }
    }
    double tx = -std::floor(minX), ty = -std::floor(minY);
    cv::Mat T = makeTranslation(tx, ty);
    s.canvasW = static_cast<int>(std::ceil(maxX) + tx);
    s.canvasH = static_cast<int>(std::ceil(maxY) + ty);
    std::vector<cv::Mat> wImgs, wMasks;
    for (size_t i = 0; i < seq.size(); ++i) {
        cv::Mat wi, mi;
        warpBilinearSelf(seq[i], T * G[i], s.canvasW, s.canvasH, wi, mi);
        wImgs.push_back(wi); wMasks.push_back(mi);
    }
    cv::Mat cnt;
    compositeOverwrite(wImgs, wMasks, s.pano, cnt);
    return s;
}

std::vector<int> pickTypicalMismatches(const std::vector<MatchInfo>& coarse,
                                       const std::vector<cv::KeyPoint>& kpA,
                                       const std::vector<cv::KeyPoint>& kpB,
                                       const cv::Mat& H) {
    // 按 RANSAC 估计的单应重投影误差大于阈值判为几何误匹配，再按偏离主方向与连线长度挑前 6 个互不挤在一起的连线
    struct Cand { int idx; double len; };
    std::vector<Cand> bad;
    for (size_t i = 0; i < coarse.size(); ++i) {
        cv::Point2d a = kpA[coarse[i].queryIdx].pt;
        cv::Point2d b = kpB[coarse[i].trainIdx].pt;
        cv::Point2d proj = applyHomography(H, a);
        double err = std::hypot(proj.x - b.x, proj.y - b.y);
        if (err > 12.0) {
            bad.push_back({static_cast<int>(i), std::hypot(b.x - a.x, b.y - a.y)});
        }
    }
    std::sort(bad.begin(), bad.end(), [](const Cand& x, const Cand& y) { return x.len > y.len; });
    std::vector<int> picked;
    for (const auto& c : bad) {
        if (picked.size() >= 6) break;
        cv::Point2d m1 = 0.5 * (kpA[coarse[c.idx].queryIdx].pt + kpB[coarse[c.idx].trainIdx].pt);
        bool farEnough = true;
        for (int j : picked) {
            cv::Point2d m2 = 0.5 * (kpA[coarse[j].queryIdx].pt + kpB[coarse[j].trainIdx].pt);
            if (std::hypot(m1.x - m2.x, m1.y - m2.y) < 45.0) { farEnough = false; break; }
        }
        if (farEnough) picked.push_back(c.idx);
    }
    for (const auto& c : bad) {
        if (picked.size() >= 6) break;
        if (std::find(picked.begin(), picked.end(), c.idx) == picked.end()) picked.push_back(c.idx);
    }
    return picked;
}

// ==================== 调参与方案调整全过程试跑（各阶段支持独立子进程运行）====================
void runTrial0(const std::string& dataDir, const std::string& outDir) {
    ensureDirMain(outDir);
    const DetectorConfig siftBase{"SIFT", kSiftFeatures, kSiftContrast, 1.2, 8};

        std::vector<double> scales;
        std::vector<cv::Size> origSizes;
        auto seq = loadSequence(dataDir, kFileNames, 1000, scales, origSizes);
        std::vector<FrameFeatures> ffs;
        for (const auto& im : seq) ffs.push_back(extractFeatures(im, siftBase, 3));

        std::vector<std::vector<double>> inlMat(5, std::vector<double>(5, 0.0));
        std::vector<std::vector<double>> ratMat(5, std::vector<double>(5, 0.0));
        std::vector<std::string> matrixRows;
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                if (i == j) continue;
                auto knn = knnCandidates(ffs[i], ffs[j], false);
                auto good = ratioFilter(knn, kFinalRatio);
                std::vector<cv::Point2d> pa, pb;
                matchesToPoints(good, ffs[i].keypoints, ffs[j].keypoints, pa, pb);
                auto est = estimateRansacSelf(pa, pb, kRansacThreshold, kRansacMaxIters,
                                              kRansacConfidence, kRansacSeed, true, true);
                inlMat[i][j] = est.inliers;
                ratMat[i][j] = est.inlierRatio;
                matrixRows.push_back("view" + std::to_string(i + 1) + ",view" + std::to_string(j + 1) + "," +
                                     std::to_string(knn.size()) + "," + std::to_string(good.size()) + "," +
                                     std::to_string(est.inliers) + "," + fmt(est.inlierRatio) + "," + fmt(est.meanReprojErr));
            }
        }
        writeCsv(joinPath(outDir, "trial0_pairwise_matrix.csv"),
                 "from_view,to_view,knn_count,refined_r0.75,ransac_inliers,inlier_ratio,mean_reproj_err", matrixRows);

        // 错误上传顺序 4,5,6,7,8 对应 view 下标 {1, 2, 0, 3, 4}
        std::vector<int> badOrder = {1, 2, 0, 3, 4};
        std::vector<cv::Mat> badSeq;
        for (int idx : badOrder) badSeq.push_back(seq[idx]);
        auto sBad = runSequenceStitch(badSeq, siftBase, kFinalRatio, kRansacThreshold, 2);
        auto sGood = runSequenceStitch(seq, siftBase, kFinalRatio, kRansacThreshold, kReferenceIndex);

        std::vector<std::string> ordRows;
        auto pushOrd = [&](const std::string& tag, const std::string& orderStr, const SequenceRunSummary& s) {
            ordRows.push_back(tag + "," + orderStr + "," + fmt(s.meanCoarse, 2) + "," + fmt(s.meanRefined, 2) + "," +
                              fmt(s.meanInliers, 2) + "," + fmt(s.minInliers, 0) + "," + fmt(s.meanInlierRatio) + "," +
                              std::to_string(s.degenerateLinks) + "," + std::to_string(s.canvasW) + "x" + std::to_string(s.canvasH));
        };
        pushOrd("trial_first_upload_order", "\"4,5,6,7,8\"", sBad);
        pushOrd("after_spatial_reorder", "\"6,4,5,7,8\"", sGood);
        writeCsv(joinPath(outDir, "trial0_order_summary.csv"),
                 "stage,original_file_order,mean_coarse,mean_refined,mean_inliers,min_inliers,mean_inlier_ratio,degenerate_link_count,canvas_wxh", ordRows);

        char ib[256], rb[256];
        std::snprintf(ib, sizeof(ib), "Adjacent pairs mean inliers=%.1f, min pair inliers=%.0f, mean inlier ratio=%.1f%%, canvas=%dx%d",
                      sBad.meanInliers, sBad.minInliers, sBad.meanInlierRatio * 100.0, sBad.canvasW, sBad.canvasH);
        std::snprintf(rb, sizeof(rb), "Adjacent pairs mean inliers=%.1f, min pair inliers=%.0f, mean inlier ratio=%.1f%%, canvas=%dx%d",
                      sGood.meanInliers, sGood.minInliers, sGood.meanInlierRatio * 100.0, sGood.canvasW, sGood.canvasH);
        std::vector<std::string> labels = {"view1(6)", "view2(4)", "view3(5)", "view4(7)", "view5(8)"};
        plotOrderDebug(outDir, sBad.pano, sGood.pano, ib, rb, inlMat, ratMat, labels);
        std::cout << "[Trial 0] Wrong order min inliers=" << sBad.minInliers
                  << " -> reordered min inliers=" << sGood.minInliers << std::endl;
    }

void runTrial1(const std::string& dataDir, const std::string& outDir) {
    ensureDirMain(outDir);
    const DetectorConfig siftBase{"SIFT", kSiftFeatures, kSiftContrast, 1.2, 8};

        std::vector<int> longSides = {800, 1000, 1200};
        std::vector<double> meanKp, meanInl, detMs;
        std::vector<std::string> rows;
        for (int L : longSides) {
            std::vector<double> sc;
            std::vector<cv::Size> osz;
            auto seq = loadSequence(dataDir, kFileNames, L, sc, osz);
            auto s = runSequenceStitch(seq, siftBase, kFinalRatio, kRansacThreshold, kReferenceIndex);
            double kpSum = 0;
            for (const auto& im : seq) kpSum += extractFeatures(im, siftBase, 1).keypoints.size();
            kpSum /= seq.size();
            meanKp.push_back(kpSum); meanInl.push_back(s.meanInliers); detMs.push_back(s.totalDetectMs);
            rows.push_back(std::to_string(L) + "," + std::to_string(seq[0].cols) + "x" + std::to_string(seq[0].rows) + "," +
                           fmt(kpSum, 1) + "," + fmt(s.meanCoarse, 2) + "," + fmt(s.meanRefined, 2) + "," +
                           fmt(s.meanInliers, 2) + "," + fmt(s.meanInlierRatio) + "," + fmt(s.meanErr, 4) + "," +
                           fmt(s.meanErr * 1000.0 / L, 4) + "," + fmt(s.totalDetectMs, 2) + "," +
                           std::to_string(s.canvasW) + "x" + std::to_string(s.canvasH));
        }
        writeCsv(joinPath(outDir, "trial1_scale.csv"),
                 "long_side,proc_size,mean_keypoints,mean_coarse,mean_refined_r0.75,mean_inliers,mean_inlier_ratio,mean_err_px,mean_err_equiv_1000px,sift_total_ms,canvas_wxh", rows);
        plotScaleTrials(joinPath(outDir, "curve_scale_trials.png"), longSides, meanKp, meanInl, detMs);
        std::cout << "[Trial 1] Long-side scale sweep done." << std::endl;
    }

void runTrial2(const std::string& dataDir, const std::string& outDir) {
    ensureDirMain(outDir);
    const DetectorConfig siftBase{"SIFT", kSiftFeatures, kSiftContrast, 1.2, 8};

        std::vector<DetectorConfig> cfgs = {
            {"SIFT", 1500, 0.04, 1.2, 8},
            {"SIFT", 3000, 0.04, 1.2, 8},
            {"SIFT", 5000, 0.04, 1.2, 8},
            {"SIFT", 3000, 0.02, 1.2, 8},
            {"SIFT", 3000, 0.06, 1.2, 8},
            {"ORB", 1500, 0.04, 1.2, 8},
            {"ORB", 3000, 0.04, 1.2, 8},
            {"ORB", 5000, 0.04, 1.2, 8},
        };
        std::vector<double> sc;
        std::vector<cv::Size> osz;
        auto seq = loadSequence(dataDir, kFileNames, kLongSide, sc, osz);
        std::vector<std::string> perImgRows, sumRows;
        std::vector<cv::KeyPoint> siftKp3000, orbKp3000;

        for (const auto& cfg : cfgs) {
            std::vector<FrameFeatures> ffs;
            for (size_t i = 0; i < seq.size(); ++i) {
                auto ff = extractFeatures(seq[i], cfg, 3);
                ffs.push_back(ff);
                perImgRows.push_back(cfg.tag() + "," + cfg.name + "," + std::to_string(cfg.nfeatures) + "," +
                                     fmt(isOrb(cfg) ? -1.0 : cfg.contrastThreshold, 3) + ",view" + std::to_string(i + 1) + "," +
                                     std::to_string(ff.keypoints.size()) + "," + fmt(ff.meanSize, 2) + "," +
                                     fmt(ff.gridCoverage) + "," + fmt(ff.gridCV) + "," + fmt(ff.detectMs, 3));
            }
            double kpM = 0, covM = 0, cvM = 0, msM = 0, coarseM = 0, refM = 0, inlM = 0, ratM = 0, errM = 0;
            for (const auto& ff : ffs) {
                kpM += ff.keypoints.size(); covM += ff.gridCoverage; cvM += ff.gridCV; msM += ff.detectMs;
            }
            for (size_t i = 0; i + 1 < seq.size(); ++i) {
                auto knn = knnCandidates(ffs[i], ffs[i + 1], isOrb(cfg));
                auto ref = ratioFilter(knn, kFinalRatio);
                std::vector<cv::Point2d> pa, pb;
                matchesToPoints(ref, ffs[i].keypoints, ffs[i + 1].keypoints, pa, pb);
                auto est = estimateRansacSelf(pa, pb, kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
                coarseM += knn.size(); refM += ref.size(); inlM += est.inliers;
                ratM += est.inlierRatio; errM += est.meanReprojErr;
            }
            int np = static_cast<int>(seq.size() - 1);
            kpM /= seq.size(); covM /= seq.size(); cvM /= seq.size(); msM /= seq.size();
            coarseM /= np; refM /= np; inlM /= np; ratM /= np; errM /= np;
            sumRows.push_back(cfg.tag() + "," + cfg.name + "," + std::to_string(cfg.nfeatures) + "," +
                              fmt(isOrb(cfg) ? -1.0 : cfg.contrastThreshold, 3) + "," + fmt(kpM, 1) + "," + fmt(covM, 4) + "," +
                              fmt(cvM, 4) + "," + fmt(msM, 2) + "," + fmt(coarseM, 1) + "," + fmt(refM, 1) + "," +
                              fmt(inlM, 2) + "," + fmt(ratM, 4) + "," + fmt(errM, 4));
            if (cfg.name == "SIFT" && cfg.nfeatures == 3000 && cfg.contrastThreshold == 0.04) siftKp3000 = ffs[2].keypoints;
            if (cfg.name == "ORB" && cfg.nfeatures == 3000) orbKp3000 = ffs[2].keypoints;
        }
        writeCsv(joinPath(outDir, "trial2_detector_per_image.csv"),
                 "config,detector,nfeatures,contrast,image,keypoints,mean_size,grid4x4_coverage,grid4x4_cv,detect_ms", perImgRows);
        writeCsv(joinPath(outDir, "trial2_detector_summary.csv"),
                 "config,detector,nfeatures,contrast,mean_keypoints,grid4x4_coverage,grid4x4_cv,detect_ms_per_img,mean_coarse,mean_refined,mean_inliers,mean_inlier_ratio,mean_reproj_err", sumRows);
        plotKeypointsComparison(joinPath(outDir, "detector_sift_vs_orb.png"), seq[2],
                                siftKp3000, "SIFT n=3000 ct=0.04 (keypoints=" + std::to_string(siftKp3000.size()) + ")",
                                orbKp3000, "ORB n=3000 scaleFactor=1.2 (keypoints=" + std::to_string(orbKp3000.size()) + ")");
        std::cout << "[Trial 2] SIFT vs ORB detector comparison done." << std::endl;
    }

void runTrial3(const std::string& dataDir, const std::string& outDir) {
    ensureDirMain(outDir);
    const DetectorConfig siftBase{"SIFT", kSiftFeatures, kSiftContrast, 1.2, 8};

        std::vector<double> sc;
        std::vector<cv::Size> osz;
        auto seq = loadSequence(dataDir, kFileNames, kLongSide, sc, osz);
        std::vector<FrameFeatures> ffs;
        for (const auto& im : seq) ffs.push_back(extractFeatures(im, siftBase, 1));
        std::vector<std::vector<MatchInfo>> knns(4), rkns(4);
        for (int i = 0; i < 4; ++i) {
            knns[i] = knnCandidates(ffs[i], ffs[i + 1], false);
            rkns[i] = knnCandidates(ffs[i + 1], ffs[i], false);
        }
        std::vector<double> rVals = {0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 1.0};
        std::vector<double> mGood, mInl, mRat;
        std::vector<std::string> sumRows, pairRows;
        for (double r : rVals) {
            double gM = 0, iM = 0, rtM = 0, erM = 0;
            int minRef = 100000;
            for (int i = 0; i < 4; ++i) {
                auto ref = ratioFilter(knns[i], r);
                std::vector<cv::Point2d> pa, pb;
                matchesToPoints(ref, ffs[i].keypoints, ffs[i + 1].keypoints, pa, pb);
                auto est = estimateRansacSelf(pa, pb, kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
                gM += ref.size(); iM += est.inliers; rtM += est.inlierRatio; erM += est.meanReprojErr;
                minRef = std::min(minRef, static_cast<int>(ref.size()));
                pairRows.push_back(fmt(r, 2) + ",0,view" + std::to_string(i + 1) + "-view" + std::to_string(i + 2) + "," +
                                   std::to_string(ref.size()) + "," + std::to_string(est.inliers) + "," +
                                   fmt(est.inlierRatio) + "," + fmt(est.meanReprojErr));
            }
            gM /= 4; iM /= 4; rtM /= 4; erM /= 4;
            mGood.push_back(gM); mInl.push_back(iM); mRat.push_back(rtM);
            sumRows.push_back(fmt(r, 2) + ",0," + fmt(gM, 2) + "," + fmt(iM, 2) + "," + fmt(rtM, 4) + "," + fmt(erM, 4) + "," + std::to_string(minRef));
        }
        // 比值测试 + 双向交叉验证
        for (double r : std::vector<double>{0.75, 0.8, 0.9}) {
            double gM = 0, iM = 0, rtM = 0, erM = 0;
            int minRef = 100000;
            for (int i = 0; i < 4; ++i) {
                auto ref = ratioFilter(knns[i], r, true, &rkns[i]);
                std::vector<cv::Point2d> pa, pb;
                matchesToPoints(ref, ffs[i].keypoints, ffs[i + 1].keypoints, pa, pb);
                auto est = estimateRansacSelf(pa, pb, kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
                gM += ref.size(); iM += est.inliers; rtM += est.inlierRatio; erM += est.meanReprojErr;
                minRef = std::min(minRef, static_cast<int>(ref.size()));
                pairRows.push_back(fmt(r, 2) + ",1,view" + std::to_string(i + 1) + "-view" + std::to_string(i + 2) + "," +
                                   std::to_string(ref.size()) + "," + std::to_string(est.inliers) + "," +
                                   fmt(est.inlierRatio) + "," + fmt(est.meanReprojErr));
            }
            gM /= 4; iM /= 4; rtM /= 4; erM /= 4;
            sumRows.push_back(fmt(r, 2) + ",1," + fmt(gM, 2) + "," + fmt(iM, 2) + "," + fmt(rtM, 4) + "," + fmt(erM, 4) + "," + std::to_string(minRef));
        }
        writeCsv(joinPath(outDir, "trial3_ratio_summary.csv"),
                 "ratio,cross_check,mean_refined,mean_inliers,mean_inlier_ratio,mean_reproj_err,min_refined_across_4_pairs", sumRows);
        writeCsv(joinPath(outDir, "trial3_ratio_per_pair.csv"),
                 "ratio,cross_check,pair,refined,inliers,inlier_ratio,mean_reproj_err", pairRows);
        plotRatioCurve(joinPath(outDir, "curve_ratio_metrics.png"), rVals, mGood, mInl, mRat);
        std::cout << "[Trial 3] Lowe ratio sweep done." << std::endl;
    }

void runTrial4(const std::string& dataDir, const std::string& outDir) {
    ensureDirMain(outDir);
    const DetectorConfig siftBase{"SIFT", kSiftFeatures, kSiftContrast, 1.2, 8};

        std::vector<double> sc;
        std::vector<cv::Size> osz;
        auto seq = loadSequence(dataDir, kFileNames, kLongSide, sc, osz);
        std::vector<FrameFeatures> ffs;
        for (const auto& im : seq) ffs.push_back(extractFeatures(im, siftBase, 1));
        std::vector<std::vector<cv::Point2d>> pAs(4), pBs(4);
        for (int i = 0; i < 4; ++i) {
            auto knn = knnCandidates(ffs[i], ffs[i + 1], false);
            auto ref = ratioFilter(knn, kFinalRatio);
            matchesToPoints(ref, ffs[i].keypoints, ffs[i + 1].keypoints, pAs[i], pBs[i]);
        }

        std::vector<double> ths = {1.0, 2.0, 3.0, 4.0, 6.0, 10.0};
        std::vector<double> mInl, mRat, mErr;
        std::vector<std::string> thSum, thPair;
        for (double t : ths) {
            double iM = 0, rM = 0, eM = 0, itM = 0;
            for (int i = 0; i < 4; ++i) {
                auto est = estimateRansacSelf(pAs[i], pBs[i], t, 10000, kRansacConfidence, kRansacSeed, true, true);
                iM += est.inliers; rM += est.inlierRatio; eM += est.meanReprojErr; itM += est.iterationsRun;
                thPair.push_back(fmt(t, 1) + ",view" + std::to_string(i + 1) + "-view" + std::to_string(i + 2) + "," +
                                 std::to_string(pAs[i].size()) + "," + std::to_string(est.inliers) + "," +
                                 fmt(est.inlierRatio) + "," + fmt(est.meanReprojErr, 4) + "," + std::to_string(est.iterationsRun));
            }
            iM /= 4; rM /= 4; eM /= 4; itM /= 4;
            mInl.push_back(iM); mRat.push_back(rM); mErr.push_back(eM);
            thSum.push_back(fmt(t, 1) + "," + fmt(iM, 2) + "," + fmt(rM, 4) + "," + fmt(eM, 4) + "," + fmt(itM, 1));
        }
        writeCsv(joinPath(outDir, "trial4_ransac_thresh_summary.csv"),
                 "threshold_px,mean_inliers,mean_inlier_ratio,mean_reproj_err,mean_iterations_run", thSum);
        writeCsv(joinPath(outDir, "trial4_ransac_thresh_per_pair.csv"),
                 "threshold_px,pair,input_matches,inliers,inlier_ratio,mean_reproj_err,iterations_run", thPair);
        plotRansacThresholdCurve(joinPath(outDir, "curve_ransac_threshold.png"), ths, mInl, mRat, mErr);

        // 最大迭代次数与自适应终止对比（计时跑 3 次平均）
        std::vector<std::string> itRows;
        for (int mi : std::vector<int>{100, 300, 1000, 3000, 10000}) {
            for (int ad = 0; ad <= 1; ++ad) {
                for (int i = 0; i < 4; ++i) {
                    auto est0 = estimateRansacSelf(pAs[i], pBs[i], kRansacThreshold, mi, kRansacConfidence, kRansacSeed, true, ad == 1);
                    auto t0 = std::chrono::steady_clock::now();
                    for (int rep = 0; rep < 3; ++rep) {
                        estimateRansacSelf(pAs[i], pBs[i], kRansacThreshold, mi, kRansacConfidence, kRansacSeed, true, ad == 1);
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 3.0;
                    itRows.push_back(std::to_string(mi) + "," + std::to_string(ad) + ",view" + std::to_string(i + 1) + "-view" +
                                     std::to_string(i + 2) + "," + std::to_string(est0.inliers) + "," +
                                     std::to_string(est0.iterationsRun) + "," + fmt(est0.meanReprojErr, 4) + "," + fmt(ms, 3));
                }
            }
        }
        writeCsv(joinPath(outDir, "trial4_ransac_iters.csv"),
                 "max_iters,adaptive_stop,pair,inliers,iterations_run,mean_reproj_err,run_ms", itRows);

        // 求解器精修与官方 findHomography 对比（加分项核心对比表，额外给出共同内点子集上的重投影误差）
        std::vector<std::string> solRows;
        for (int i = 0; i < 4; ++i) {
            auto eDlt = estimateRansacSelf(pAs[i], pBs[i], kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, false, true);
            auto eLm = estimateRansacSelf(pAs[i], pBs[i], kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
            std::vector<uchar> cvMask;
            cv::Mat Hcv = officialFindHomographyRansac(pAs[i], pBs[i], kRansacThreshold, kRansacMaxIters, kRansacConfidence, cvMask);
            auto eCv = wrapExternalH(Hcv, pAs[i], pBs[i], cvMask, -1);
            std::string pairTag = "view" + std::to_string(i + 1) + "-view" + std::to_string(i + 2);
            std::vector<std::pair<std::string, HomographyEstimate>> group = {{"self_dlt_no_lm", eDlt}, {"self_dlt_lm", eLm}, {"cv_findhomography_ransac", eCv}};
            for (const auto& kv : group) {
                double relH = cv::norm(kv.second.H - eLm.H, cv::NORM_L2) / std::max(1e-12, cv::norm(eLm.H, cv::NORM_L2));
                double errCommon = meanReprojError(pAs[i], pBs[i], kv.second.H, &eDlt.inlierMask);
                solRows.push_back(pairTag + "," + kv.first + "," + std::to_string(kv.second.inliers) + "," +
                                  fmt(kv.second.inlierRatio) + "," + fmt(kv.second.meanReprojErr, 6) + "," +
                                  fmt(kv.second.medianReprojErr, 6) + "," + fmt(errCommon, 6) + "," + fmt(relH, 8));
            }
        }
        writeCsv(joinPath(outDir, "trial4_solver_compare.csv"),
                 "pair,method,inliers,inlier_ratio,mean_err_own_inliers,median_err_own_inliers,mean_err_on_common_self_dlt_inliers,rel_H_frobenius_vs_self_dlt_lm", solRows);

        // 随机种子稳定性
        std::vector<std::string> seedRows;
        for (unsigned int sd : std::vector<unsigned int>{42, 7, 123, 2026, 999}) {
            for (int i = 0; i < 4; ++i) {
                auto est = estimateRansacSelf(pAs[i], pBs[i], kRansacThreshold, 500, kRansacConfidence, sd, true, false);
                seedRows.push_back(std::to_string(sd) + ",view" + std::to_string(i + 1) + "-view" + std::to_string(i + 2) + "," +
                                   std::to_string(est.inliers) + "," + fmt(est.inlierRatio, 4) + "," + fmt(est.meanReprojErr, 4));
            }
        }
        writeCsv(joinPath(outDir, "trial4_seeds.csv"), "seed,pair,inliers_fixed500iters,inlier_ratio,mean_reproj_err", seedRows);
        std::cout << "[Trial 4] RANSAC tuning sweep done." << std::endl;
    }

// 正式实验入口。先提取与匹配，再估计相邻单应矩阵，最后统一投影并比较拼接方式。
// trial0 到 trial4 是独立的参数实验，本函数直接使用文件开头的定稿参数。
void runQ3Final(const std::string& dataDir, const std::string& outDir) {
    ensureDirMain(outDir);
    ensureDirMain(joinPath(outDir, "details"));
    std::cout << "\n========== [Q3 FINAL] Official pipeline with fixed constants ==========" << std::endl;

    std::vector<double> scales;
    std::vector<cv::Size> origSizes;
    auto seq = loadSequence(dataDir, kFileNames, kLongSide, scales, origSizes);
    std::vector<std::string> viewNames = {"view1.jpg", "view2.jpg", "view3.jpg", "view4.jpg", "view5.jpg"};

    const DetectorConfig detCfg{"SIFT", kSiftFeatures, kSiftContrast, 1.2, 8};
    std::vector<FrameFeatures> ffs;
    for (const auto& im : seq) ffs.push_back(extractFeatures(im, detCfg, 3));

    // ---- 3.1 特征点提取 ----
    {
        std::vector<std::string> rows;
        std::vector<std::vector<cv::KeyPoint>> kps;
        std::vector<std::string> labels;
        for (int i = 0; i < 5; ++i) {
            const auto& f = ffs[i];
            kps.push_back(f.keypoints);
            labels.push_back(viewNames[i] + " (SIFT)");
            rows.push_back(viewNames[i] + ",SIFT," + std::to_string(kSiftFeatures) + "," + fmt(kSiftContrast, 2) + "," +
                           std::to_string(f.keypoints.size()) + "," + fmt(f.meanSize, 2) + "," + fmt(f.meanResponse, 3) + "," +
                           fmt(f.gridCoverage, 4) + "," + fmt(f.gridCV, 4) + "," + fmt(f.detectMs, 3));
        }
        writeCsv(joinPath(outDir, "keypoints.csv"),
                 "image,detector,nfeatures_max,contrast_threshold,keypoints,mean_scale_circle_size,mean_response,grid4x4_coverage,grid4x4_cv,detect_ms", rows);
        plotKeypoints(outDir, seq, kps, labels);
        std::cout << "[Final 3.1] Keypoints detected." << std::endl;
    }

    // ---- 3.2 匹配与初步筛选 + 3.3 相邻单应估计 ----
    std::vector<HomographyEstimate> selfR(4), selfDLTOnly(4), cvR(4);
    std::vector<std::vector<MatchInfo>> knnAll(4), coarseAll(4), refinedAll(4);
    std::vector<std::vector<cv::Point2d>> ptsA(4), ptsB(4);
    std::vector<PairVisData> pairVis;

    std::vector<std::string> matchRows, hRows, h4Rows, hCvRows;
    for (int i = 0; i < 4; ++i) {
        knnAll[i] = knnCandidates(ffs[i], ffs[i + 1], false);
        coarseAll[i] = coarseMatches(knnAll[i]);
        refinedAll[i] = ratioFilter(knnAll[i], kFinalRatio, false, nullptr);
        matchesToPoints(refinedAll[i], ffs[i].keypoints, ffs[i + 1].keypoints, ptsA[i], ptsB[i]);

        selfR[i] = estimateRansacSelf(ptsA[i], ptsB[i], kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
        selfDLTOnly[i] = estimateRansacSelf(ptsA[i], ptsB[i], kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, false, true);
        std::vector<uchar> cvMask;
        cv::Mat Hcv = officialFindHomographyRansac(ptsA[i], ptsB[i], kRansacThreshold, kRansacMaxIters, kRansacConfidence, cvMask);
        cvR[i] = wrapExternalH(Hcv, ptsA[i], ptsB[i], cvMask, -1);

        std::string pairName = "view" + std::to_string(i + 1) + "-view" + std::to_string(i + 2);
        // matches_summary 行：方案 A 粗匹配（在其上跑 RANSAC 统计内点供对照）、方案 B 各档比值与交叉验证
        auto pushMatchRow = [&](const std::string& scheme, double r, int cc, const std::vector<MatchInfo>& ms, const HomographyEstimate& e) {
            matchRows.push_back(pairName + "," + scheme + "," + fmt(r, 2) + "," + std::to_string(cc) + "," +
                                std::to_string(ms.size()) + "," + std::to_string(e.inliers) + "," +
                                fmt(e.inlierRatio, 4) + "," + fmt(e.meanReprojErr, 4));
        };
        std::vector<cv::Point2d> caP, cbP;
        matchesToPoints(coarseAll[i], ffs[i].keypoints, ffs[i + 1].keypoints, caP, cbP);
        auto estCoarse = estimateRansacSelf(caP, cbP, kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
        pushMatchRow("A_coarse_NN", 0.0, 0, coarseAll[i], estCoarse);
        for (double r : std::vector<double>{0.6, 0.75, 0.9}) {
            auto rr = ratioFilter(knnAll[i], r);
            std::vector<cv::Point2d> ra, rb;
            matchesToPoints(rr, ffs[i].keypoints, ffs[i + 1].keypoints, ra, rb);
            auto er = estimateRansacSelf(ra, rb, kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
            pushMatchRow("B_Lowe_ratio", r, 0, rr, er);
        }
        pushMatchRow("B_Lowe_ratio_final", kFinalRatio, 0, refinedAll[i], selfR[i]);
        {
            auto rk = knnCandidates(ffs[i + 1], ffs[i], false);
            auto rcc = ratioFilter(knnAll[i], kFinalRatio, true, &rk);
            std::vector<cv::Point2d> ra, rb;
            matchesToPoints(rcc, ffs[i].keypoints, ffs[i + 1].keypoints, ra, rb);
            auto er = estimateRansacSelf(ra, rb, kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
            pushMatchRow("B_Lowe_plus_crosscheck", kFinalRatio, 1, rcc, er);
        }

        const auto& e = selfR[i];
        const double* h = e.H.ptr<double>(0);
        hRows.push_back(pairName + "," + std::to_string(coarseAll[i].size()) + "," + std::to_string(refinedAll[i].size()) + "," +
                        std::to_string(e.inliers) + "," + fmt(e.inlierRatio) + "," + fmt(e.meanReprojErr) + "," + fmt(e.medianReprojErr) + "," +
                        fmt(h[0]) + "," + fmt(h[1]) + "," + fmt(h[2]) + "," + fmt(h[3]) + "," + fmt(h[4]) + "," + fmt(h[5]) + "," +
                        fmt(h[6]) + "," + fmt(h[7]) + "," + fmt(h[8]));
        h4Rows.push_back(pairName + ",\"[" + fmt(h[0], 4) + "," + fmt(h[1], 4) + "," + fmt(h[2], 4) + "]\",\"[" +
                         fmt(h[3], 4) + "," + fmt(h[4], 4) + "," + fmt(h[5], 4) + "]\",\"[" + fmt(h[6], 4) + "," + fmt(h[7], 4) + "," + fmt(h[8], 4) + "]\"");

        // 自写 vs OpenCV findHomography 对比行（含共同内点子集误差，保证公平）
        for (const auto& kv : std::vector<std::pair<std::string, HomographyEstimate>>{
                 {"self_dlt_no_lm", selfDLTOnly[i]}, {"self_dlt_lm", selfR[i]}, {"cv_findhomography_ransac", cvR[i]}}) {
            double errCommon = meanReprojError(ptsA[i], ptsB[i], kv.second.H, &selfDLTOnly[i].inlierMask);
            double relH = cv::norm(kv.second.H - selfR[i].H, cv::NORM_L2) / std::max(1e-12, cv::norm(selfR[i].H, cv::NORM_L2));
            hCvRows.push_back(pairName + "," + kv.first + "," + std::to_string(kv.second.inliers) + "," +
                              fmt(kv.second.inlierRatio) + "," + fmt(kv.second.meanReprojErr, 6) + "," +
                              fmt(kv.second.medianReprojErr, 6) + "," + fmt(errCommon, 6) + "," + fmt(relH, 8));
        }

        PairVisData pv;
        pv.pairLabel = "Pair " + std::to_string(i + 1) + "-" + std::to_string(i + 2) + " (view" + std::to_string(i + 1) + " -> view" + std::to_string(i + 2) + ")";
        pv.fileStem = "pair" + std::to_string(i + 1) + std::to_string(i + 2);
        pv.imgA = seq[i]; pv.imgB = seq[i + 1];
        pv.kpA = ffs[i].keypoints; pv.kpB = ffs[i + 1].keypoints;
        pv.coarse = coarseAll[i]; pv.refined = refinedAll[i]; pv.ransac = selfR[i];
        pv.coarseMismatchIdx = pickTypicalMismatches(coarseAll[i], pv.kpA, pv.kpB, selfR[i].H);
        pairVis.push_back(pv);
    }

    writeCsv(joinPath(outDir, "matches_summary.csv"),
             "image_pair,scheme,ratio,cross_check,matches,ransac_inliers,inlier_ratio,mean_reproj_err", matchRows);
    writeCsv(joinPath(outDir, "homography_pairs.csv"),
             "pair,coarse_matches,input_refined_matches,ransac_inliers,inlier_ratio,mean_reproj_err_px,median_reproj_err_px,h00,h01,h02,h10,h11,h12,h20,h21,h22", hRows);
    writeCsv(joinPath(outDir, "homography_4dec.csv"), "pair,row0,row1,row2", h4Rows);
    writeCsv(joinPath(outDir, "homography_cv_compare.csv"),
             "pair,method,inliers,inlier_ratio,mean_err_own_inliers,median_err_own_inliers,mean_err_on_common_self_dlt_inliers,rel_H_frobenius_vs_self_dlt_lm", hCvRows);

    plotMatchesSuite(outDir, pairVis, kFinalRatio);
    {
        std::vector<double> rs = {0.6, 0.75, 0.9};
        std::vector<std::vector<MatchInfo>> ms;
        for (double r : rs) ms.push_back(ratioFilter(knnAll[2], r));
        plotRatioSampleCompare(joinPath(outDir, "ratio_threshold_compare.png"), pairVis[2], rs, ms);
    }
    std::cout << "[Final 3.2/3.3] Matches & self RANSAC homographies done." << std::endl;

    // ---- 3.3 抗粗差对比实验（在放宽阈值 r=0.95 引入更多误匹配的输入上做 LS / 四点直接 / 自写 RANSAC / OpenCV RANSAC）----
    const double kLooseRatioForOutlierDemo = 0.95;
    {
        std::vector<std::string> robRows;
        std::vector<std::vector<cv::Point2d>> allQuadsLs(4), allQuadsR(4);
        std::vector<cv::Mat> allDstImgs(4);
        std::vector<std::string> pairNames;
        std::vector<double> quadShiftLs;
        std::vector<cv::Mat> adjHls(4), adjHr(4);
        int mainDemoIdx = 0;
        double worstShift = -1.0;

        for (int i = 0; i < 4; ++i) {
            auto knn = knnCandidates(ffs[i], ffs[i + 1], false);
            auto loose = ratioFilter(knn, kLooseRatioForOutlierDemo);
            std::vector<cv::Point2d> la, lb;
            matchesToPoints(loose, ffs[i].keypoints, ffs[i + 1].keypoints, la, lb);

            auto ls = estimateDLTLeastSquares(la, lb, false);
            auto lsLm = estimateDLTLeastSquares(la, lb, true);
            // 与自写 RANSAC 第一次抽样完全一致的 4 点索引
            int nL = static_cast<int>(la.size());
            CV_Assert(nL >= 4);
            std::mt19937 rng(kRansacSeed);
            std::vector<int> idx(nL);
            std::iota(idx.begin(), idx.end(), 0);
            std::vector<cv::Point2d> s4(4), d4(4);
            std::vector<int> sampleIdx4(4);
            for (int k = 0; k < 4; ++k) {
                int j = k + static_cast<int>(rng() % static_cast<unsigned int>(nL - k));
                std::swap(idx[k], idx[j]);
                sampleIdx4[k] = idx[k];
                s4[k] = la[idx[k]]; d4[k] = lb[idx[k]];
            }
            HomographyEstimate e4 = estimateFourPointDirect(s4, d4);
            // e4 内点误差应按全部输入点统计无意义，记录其全点重投影误差与四角偏移即可

            auto rs = estimateRansacSelf(la, lb, kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
            // 干净真值参考内点集：在 r=kFinalRatio 精匹配上稳健估计出的内点集对应的匹配对作为统一评价子集
            auto cleanRef = estimateRansacSelf(ptsA[i], ptsB[i], kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
            std::vector<cv::Point2d> cleanSrc, cleanDst;
            for (size_t k = 0; k < refinedAll[i].size(); ++k) {
                if (cleanRef.inlierMask[k]) { cleanSrc.push_back(ptsA[i][k]); cleanDst.push_back(ptsB[i][k]); }
            }

            std::vector<uchar> cvMask;
            cv::Mat HcvM = officialFindHomographyRansac(la, lb, kRansacThreshold, kRansacMaxIters, kRansacConfidence, cvMask);
            auto cvE = wrapExternalH(HcvM, la, lb, cvMask, -1);

            std::vector<cv::Point2d> corners = imageCorners(seq[i].cols, seq[i].rows);
            auto qLs = applyHomography(ls.H, corners);
            auto qLsLm = applyHomography(lsLm.H, corners);
            auto q4 = applyHomography(e4.H, corners);
            auto qR = applyHomography(rs.H, corners);
            auto qCv = applyHomography(cvE.H, corners);

            auto meanShift = [&](const std::vector<cv::Point2d>& qa, const std::vector<cv::Point2d>& qb) {
                double s = 0;
                for (int k = 0; k < 4; ++k) s += std::hypot(qa[k].x - qb[k].x, qa[k].y - qb[k].y);
                return s / 4.0;
            };
            double aR = std::max(1.0, polygonArea(qR));

            auto pushRob = [&](const std::string& mname, const HomographyEstimate& est, const std::vector<cv::Point2d>& q,
                               const std::string& extra = "") {
                double sh = meanShift(q, qR);
                double cleanErr = meanReprojError(cleanSrc, cleanDst, est.H);
                double allMean = meanReprojError(la, lb, est.H);
                double allMed = medianReprojError(la, lb, est.H);
                robRows.push_back("view" + std::to_string(i + 1) + "-view" + std::to_string(i + 2) + ",r=" + fmt(kLooseRatioForOutlierDemo, 2) + "," +
                                  std::to_string(loose.size()) + "," + std::to_string(rs.inliers) + "," + fmt(1.0 - rs.inlierRatio, 4) + "," +
                                  mname + "," + fmt(allMean, 3) + "," + fmt(allMed, 3) + "," + fmt(cleanErr, 3) + "," +
                                  fmt(sh, 2) + "," + fmt(polygonArea(q) / aR, 3) + "," + "\"" + extra + "\"");
            };
            pushRob("LS_all_DLT_no_rejection", ls, qLs);
            pushRob("LS_all_DLT_plus_LM", lsLm, qLsLm);
            pushRob("Four_point_first_RANSAC_sample", e4, q4, csvInts(sampleIdx4));
            pushRob("Self_RANSAC", rs, qR);
            pushRob("OpenCV_RANSAC", cvE, qCv);

            allQuadsLs[i] = qLs; allQuadsR[i] = qR; allDstImgs[i] = seq[i + 1];
            pairNames.push_back("Pair " + std::to_string(i + 1) + "-" + std::to_string(i + 2) + " (LS yellow vs RANSAC green)");
            adjHls[i] = ls.H; adjHr[i] = rs.H;
            quadShiftLs.push_back(meanShift(qLs, qR));
            if (quadShiftLs[i] > worstShift) { worstShift = quadShiftLs[i]; mainDemoIdx = i; }
        }
        writeCsv(joinPath(outDir, "outlier_robustness.csv"),
                 "pair,input_setting,input_matches,ransac_inliers_on_input,outlier_ratio_est,method,mean_err_all_input,median_err_all_input,mean_err_on_clean_inliers,quad_corner_shift_vs_ransac_px,quad_area_ratio_vs_ransac,extra", robRows);

        // 用 LS 单应与 RANSAC 单应分别链式拼全景，直观展示拼接破坏差异
        std::vector<cv::Size> szs;
        for (const auto& im : seq) szs.push_back(im.size());
        auto buildPanoFromH = [&](const std::vector<cv::Mat>& Hn) {
            auto G = chainToReference(Hn, kReferenceIndex);
            int W, H; cv::Mat T;
            std::vector<std::vector<cv::Point2d>> q;
            computeCanvasTransform(G, szs, W, H, T, q);
            if (W <= 0 || H <= 0 || 1LL * W * H > 60000000) { W = 1000; H = 750; T = makeTranslation(100.0, 50.0); }
            cv::Mat canvas = cv::Mat::zeros(H, W, CV_8UC3);
            cv::Mat cov = cv::Mat::zeros(H, W, CV_8UC1);
            for (size_t k = 0; k < seq.size(); ++k) {
                cv::Mat wi, mi;
                warpBilinearSelf(seq[k], T * G[k], W, H, wi, mi);
                for (int y = 0; y < H; ++y) {
                    const uchar* mr = mi.ptr<uchar>(y);
                    uchar* cr = cov.ptr<uchar>(y);
                    const cv::Vec3b* ir = wi.ptr<cv::Vec3b>(y);
                    cv::Vec3b* dr = canvas.ptr<cv::Vec3b>(y);
                    for (int x = 0; x < W; ++x) if (mr[x]) { dr[x] = ir[x]; cr[x] = 1; }
                }
            }
            return canvas;
        };
        cv::Mat panoLsDamage = buildPanoFromH(adjHls);
        cv::Mat panoRansacClean = buildPanoFromH(adjHr);
        saveImage(joinPath(outDir, "details/panorama_ls_unfiltered_homography.png"), panoLsDamage);

        int di = mainDemoIdx;
        // 重新取主展示对的全套四角数据画图
        auto knn = knnCandidates(ffs[di], ffs[di + 1], false);
        auto loose = ratioFilter(knn, kLooseRatioForOutlierDemo);
        std::vector<cv::Point2d> la, lb;
        matchesToPoints(loose, ffs[di].keypoints, ffs[di + 1].keypoints, la, lb);
        auto ls = estimateDLTLeastSquares(la, lb, false);
        int nL = static_cast<int>(la.size());
            CV_Assert(nL >= 4);
        std::mt19937 rng(kRansacSeed);
        std::vector<int> idx(nL);
        std::iota(idx.begin(), idx.end(), 0);
        std::vector<cv::Point2d> s4(4), d4(4);
        for (int k = 0; k < 4; ++k) {
            int j = k + static_cast<int>(rng() % static_cast<unsigned int>(nL - k));
            std::swap(idx[k], idx[j]);
            s4[k] = la[idx[k]]; d4[k] = lb[idx[k]];
        }
        auto e4 = estimateFourPointDirect(s4, d4);
        auto rs = estimateRansacSelf(la, lb, kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
        std::vector<uchar> cvMask;
        cv::Mat HcvM = officialFindHomographyRansac(la, lb, kRansacThreshold, kRansacMaxIters, kRansacConfidence, cvMask);

        std::vector<cv::Point2d> corners = imageCorners(seq[di].cols, seq[di].rows);
        // stitchZoomBox 选主全景中央笔记本区域（若画布尺寸变化按画布比例取）
        int Wc = panoRansacClean.cols, Hc = panoRansacClean.rows;
        cv::Rect zbox(cvRound(Wc * 0.30), cvRound(Hc * 0.34), cvRound(Wc * 0.10), cvRound(Hc * 0.12));
        zbox.width = std::max(80, zbox.width);
        zbox.height = std::max(60, zbox.height);

        plotOutlierRobustness(outDir, seq[di + 1],
                              "Pair " + std::to_string(di + 1) + "-" + std::to_string(di + 2) + " at loose r=0.95 (input " + std::to_string(loose.size()) + " matches, RANSAC inliers " + std::to_string(rs.inliers) + ")",
                              applyHomography(ls.H, corners), applyHomography(e4.H, corners),
                              applyHomography(rs.H, corners), applyHomography(HcvM, corners),
                              ls.meanReprojErr, rs.meanReprojErr,
                              panoLsDamage, panoRansacClean, zbox,
                              allQuadsLs, allQuadsR, pairNames, allDstImgs);
        std::cout << "[Final 3.3] Outlier robustness experiment done (main demo pair index " << di << ")." << std::endl;
    }

    // ---- 3.4 中间帧基准链式变换、全局画布与全景拼接（直接覆盖 + 附加羽化对照 + 自写 warp 对比）----
    std::vector<cv::Mat> Hnext(4);
    for (int i = 0; i < 4; ++i) Hnext[i] = selfR[i].H;
    auto G = chainToReference(Hnext, kReferenceIndex);
    {
        std::vector<std::string> rows;
        for (int i = 0; i < 5; ++i) {
            const double* h = G[i].ptr<double>(0);
            std::string role = i < kReferenceIndex ? "left_branch (chain multiply H_{k+1,k})" :
                               (i == kReferenceIndex ? "middle reference (identity)" : "right branch (chain multiply H_{k,k+1}^-1)");
            std::string r4 = fmt(h[0], 4) + " " + fmt(h[1], 4) + " " + fmt(h[2], 4) + " ; " +
                             fmt(h[3], 4) + " " + fmt(h[4], 4) + " " + fmt(h[5], 4) + " ; " +
                             fmt(h[6], 4) + " " + fmt(h[7], 4) + " " + fmt(h[8], 4);
            rows.push_back(std::to_string(i + 1) + "," + viewNames[i] + "," + "\"" + role + "\"," +
                           fmt(h[0]) + "," + fmt(h[1]) + "," + fmt(h[2]) + "," +
                           fmt(h[3]) + "," + fmt(h[4]) + "," + fmt(h[5]) + "," +
                           fmt(h[6]) + "," + fmt(h[7]) + "," + fmt(h[8]) + ",\"" + r4 + "\"");
        }
        writeCsv(joinPath(outDir, "chain_global_homographies.csv"),
                 "frame_index,file,branch_role,g00,g01,g02,g10,g11,g12,g20,g21,g22,G_4dec_rows", rows);
    }

    std::vector<cv::Size> sizes;
    for (const auto& im : seq) sizes.push_back(im.size());
    int W = 0, H = 0;
    cv::Mat T;
    std::vector<std::vector<cv::Point2d>> quadsInCanvas;
    computeCanvasTransform(G, sizes, W, H, T, quadsInCanvas);

    std::vector<cv::Mat> wSelf(5), mSelf(5), wCv(5), mCv(5);
    for (int i = 0; i < 5; ++i) {
        cv::Mat M = T * G[i];
        warpBilinearSelf(seq[i], M, W, H, wSelf[i], mSelf[i]);
        officialWarpPerspectiveLinear(seq[i], M, W, H, wCv[i], mCv[i]);
    }
    cv::Mat panoOverwrite, panoCount, panoCvOverwrite, panoCvCount;
    compositeOverwrite(wSelf, mSelf, panoOverwrite, panoCount);
    compositeOverwrite(wCv, mCv, panoCvOverwrite, panoCvCount);
    saveImage(joinPath(outDir, "panorama.png"), panoOverwrite);
    saveImage(joinPath(outDir, "details/panorama_cv_warp_overwrite.png"), panoCvOverwrite);

    cv::Mat panoFeather;
    compositeFeather(seq, G, sizes, W, H, T, panoFeather);
    saveImage(joinPath(outDir, "panorama_feather.png"), panoFeather);
    saveImage(joinPath(outDir, "panorama_seam.png"), seamComposite(wSelf, mSelf));

    // 单帧纯插值对比（排除覆盖顺序影响）与整幅全景覆盖对比
    {
        cv::Mat selfOnly, selfOnlyM, cvOnly, cvOnlyM;
        warpBilinearSelf(seq[0], T * G[0], W, H, selfOnly, selfOnlyM);
        officialWarpPerspectiveLinear(seq[0], T * G[0], W, H, cvOnly, cvOnlyM);
        double maeSingle = maeOfOverlap(selfOnly, selfOnlyM, cvOnly, cvOnlyM);
        double psnrSingle = psnrOfOverlap(selfOnly, selfOnlyM, cvOnly, cvOnlyM);
        double maeFull = maeOfOverlap(panoOverwrite, panoCount, panoCvOverwrite, panoCvCount);
        double psnrFull = psnrOfOverlap(panoOverwrite, panoCount, panoCvOverwrite, panoCvCount);

        std::vector<std::string> wrows = {
            "single_frame_view1_pure_warp," + fmt(maeSingle, 6) + "," + fmt(psnrSingle, 4) + ",Only pixels valid in both masks compared (removes overwrite-order and border policy effects)",
            "full_panorama_overwrite_5frames," + fmt(maeFull, 6) + "," + fmt(psnrFull, 4) + "5 frames drawn in same order; self uses strict 4-tap inside mask, OpenCV uses INTER_LINEAR + nearest warped mask"
        };
        // 修正 CSV 行 2 分隔符格式
        wrows[1] = "full_panorama_overwrite_5frames," + fmt(maeFull, 6) + "," + fmt(psnrFull, 4) + ",5 frames drawn in same order on common valid pixels";
        writeCsv(joinPath(outDir, "warp_self_vs_cv.csv"), "comparison,mae_gray_levels,psnr_db,notes", wrows);
        plotWarpComparison(outDir, panoOverwrite, panoCount, panoCvOverwrite, panoCvCount, maeFull, psnrFull,
                           cv::Rect(cvRound(W * 0.36), cvRound(H * 0.42), 180, 120));
        std::cout << "[Final warp] MAE single=" << maeSingle << " PSNR single=" << psnrSingle
                  << " | full MAE=" << maeFull << " PSNR=" << psnrFull << std::endl;
    }

    // 自写 DLT+RANSAC 单应链 vs OpenCV findHomography 单应链的最终拼接效果定量对比（加分项要求）
    {
        std::vector<cv::Mat> HnextCv(4);
        for (int i = 0; i < 4; ++i) { CV_Assert(cvR[i].H.rows == 3); HnextCv[i] = cvR[i].H.clone(); }
        auto Gcv = chainToReference(HnextCv, kReferenceIndex);
        // 故意映射到与主全景完全相同的画布 T 和 (W, H)，确保差异纯粹来自单应估计值而非画布裁切
        std::vector<cv::Mat> wCvH(5), mCvH(5);
        for (int i = 0; i < 5; ++i) {
            cv::Mat M = T * Gcv[i];
            warpBilinearSelf(seq[i], M, W, H, wCvH[i], mCvH[i]);
        }
        cv::Mat panoCvH, cntCvH;
        compositeOverwrite(wCvH, mCvH, panoCvH, cntCvH);
        saveImage(joinPath(outDir, "panorama_cv_homography.png"), panoCvH);
        saveImage(joinPath(outDir, "details/cv_chain_seam.png"), seamComposite(wCvH, mCvH));
        double maeH = maeOfOverlap(panoOverwrite, panoCount, panoCvH, cntCvH);
        double psnrH = psnrOfOverlap(panoOverwrite, panoCount, panoCvH, cntCvH);
        writeCsv(joinPath(outDir, "homography_panorama_compare.csv"),
                 "comparison,canvas_width,canvas_height,mae_gray_levels,psnr_db",
                 {"self_dlt_ransac_vs_opencv_findhomography_chains," + std::to_string(W) + "," + std::to_string(H) + "," + fmt(maeH, 6) + "," + fmt(psnrH, 4)});
        plotPanoPairCompare(joinPath(outDir, "homography_self_vs_cv_panorama.png"), panoOverwrite, panoCount,
                            panoCvH, cntCvH, "Self DLT+RANSAC", "OpenCV findHomography", maeH, psnrH,
                            cv::Rect(cvRound(W * 0.36), cvRound(H * 0.42), 180, 120));
        std::cout << "[Final H compare] Self vs CV homography chains MAE=" << maeH << " PSNR=" << psnrH << std::endl;
    }

    // 重叠率统计（在统一基准画布坐标系下计算相邻两帧掩码的交集与并集）
    std::vector<double> overlapIousNext(4, 0.0);
    {
        std::vector<std::string> rows;
        for (int i = 0; i < 4; ++i) {
            long long inter = 0, uni = 0, aCnt = 0, bCnt = 0;
            for (int y = 0; y < H; ++y) {
                const uchar* a = mSelf[i].ptr<uchar>(y);
                const uchar* b = mSelf[i + 1].ptr<uchar>(y);
                for (int x = 0; x < W; ++x) {
                    bool va = a[x] > 0, vb = b[x] > 0;
                    if (va) ++aCnt;
                    if (vb) ++bCnt;
                    if (va && vb) ++inter;
                    if (va || vb) ++uni;
                }
            }
            double iou = uni > 0 ? static_cast<double>(inter) / uni : 0.0;
            overlapIousNext[i] = iou;
            rows.push_back("view" + std::to_string(i + 1) + "-view" + std::to_string(i + 2) + "," +
                           std::to_string(inter) + "," + std::to_string(uni) + "," + fmt(iou, 4) + "," +
                           fmt(inter / double(aCnt), 4) + "," + fmt(inter / double(bCnt), 4) + "," +
                           fmt(inter / double(std::min(aCnt, bCnt)), 4));
        }
        writeCsv(joinPath(outDir, "overlap_summary.csv"),
                 "adjacent_pair,intersection_px,union_px,overlap_iou,inter_over_left_area,inter_over_right_area,inter_over_smaller_area", rows);
    }
    plotInputSequence(outDir, seq, viewNames, origSizes, overlapIousNext);

    // 基准帧选择对比实验（思考题定量回答：最左 ref=0、中间 ref=2、最右 ref=4）
    {
        std::vector<std::string> rows;
        std::vector<std::vector<std::vector<cv::Point2d>>> quadsPerRef;
        std::vector<cv::Size> canvasSizes;
        std::vector<cv::Mat> panos;
        std::vector<std::string> titles, subtitles;
        const std::vector<std::string> refLabels = {"Leftmost reference (Frame 1)", "Middle reference (Frame 3)", "Rightmost reference (Frame 5)"};
        int refIds[3] = {0, kReferenceIndex, 4};
        for (int k = 0; k < 3; ++k) {
            int rIdx = refIds[k];
            auto Gr = chainToReference(Hnext, rIdx);
            int Wr, Hr; cv::Mat Tr;
            std::vector<std::vector<cv::Point2d>> qr;
            computeCanvasTransform(Gr, sizes, Wr, Hr, Tr, qr);
            // 保留原尺度的几何指标，只对端帧对照预览限宽，避免分配上亿像素的中间图。
            double scale = rIdx == kReferenceIndex ? 1.0 : std::min(1.0, 3500.0 / std::max(Wr,Hr));
            cv::Mat preview = (cv::Mat_<double>(3,3) << scale,0,0,0,scale,0,0,0,1);
            std::vector<cv::Mat> wi(5), mi(5);
            std::vector<double> hStretch, aScale;
            for (int i = 0; i < 5; ++i) {
                warpBilinearSelf(seq[i], preview * Tr * Gr[i], cvCeil(scale*Wr), cvCeil(scale*Hr), wi[i], mi[i]);
                hStretch.push_back(quadHorizontalStretch(qr[i], sizes[i].width));
                aScale.push_back(polygonArea(qr[i]) / double(sizes[i].width * sizes[i].height));
            }
            cv::Mat p, cnt;
            compositeOverwrite(wi, mi, p, cnt);
            if (rIdx != kReferenceIndex) {
                saveImage(joinPath(outDir, rIdx == 0 ? "panorama_ref_first.png" : "panorama_ref_last.png"), p);
            }
            double hMin = *std::min_element(hStretch.begin(), hStretch.end());
            double hMax = *std::max_element(hStretch.begin(), hStretch.end());
            double aMin = *std::min_element(aScale.begin(), aScale.end());
            double aMax = *std::max_element(aScale.begin(), aScale.end());
            rows.push_back(std::string(rIdx == 0 ? "leftmost" : (rIdx == kReferenceIndex ? "middle" : "rightmost")) + "," +
                           std::to_string(rIdx + 1) + "," + viewNames[rIdx] + "," + std::to_string(Wr) + "," + std::to_string(Hr) + "," +
                           fmt(double(Wr) * Hr / 1e6, 3) + "," + fmt(hMin, 4) + "," + fmt(hMax, 4) + "," + fmt(hMax / std::max(1e-9, hMin), 4) + "," +
                           fmt(aMin, 4) + "," + fmt(aMax, 4) + "," + fmt(aScale[0], 4) + "," + fmt(aScale[2], 4) + "," + fmt(aScale[4], 4));
            quadsPerRef.push_back(qr);
            canvasSizes.push_back(cv::Size(Wr, Hr));
            panos.push_back(p);
            titles.push_back(refLabels[k]);
            subtitles.push_back("Canvas " + std::to_string(Wr) + "x" + std::to_string(Hr) + " px (" + fmt(double(Wr) * Hr / 1e6, 2) + " MP), max horizontal stretch = " + fmt(hMax, 2) + "x | preview " + std::to_string(p.cols) + "x" + std::to_string(p.rows));
        }
        writeCsv(joinPath(outDir, "baseline_reference_comparison.csv"),
                 "choice,ref_frame_index,ref_file,canvas_w,canvas_h,canvas_megapixels,min_h_stretch,max_h_stretch,h_stretch_max_over_min,area_scale_min,area_scale_max,area_scale_frame1,area_scale_frame3,area_scale_frame5", rows);
        plotBaselineBoxes(joinPath(outDir, "baseline_quads_boxes.png"), quadsPerRef, canvasSizes, refLabels);
        plotPanoramaComparison(joinPath(outDir, "baseline_frame_compare.png"), panos, titles, subtitles);
    }

    // 链式累积误差与非相邻帧直接匹配对照（第 1 帧与第 3 帧 chain G_0 vs direct H_{3<-1}）
    {
        std::vector<std::string> rows;
        for (int i = 0; i < 3; ++i) {
            int j = i + 2; // 隔一帧配对
            auto knn = knnCandidates(ffs[i], ffs[j], false);
            auto ref = ratioFilter(knn, kFinalRatio);
            std::vector<cv::Point2d> pa, pb;
            matchesToPoints(ref, ffs[i].keypoints, ffs[j].keypoints, pa, pb);
            auto direct = estimateRansacSelf(pa, pb, kRansacThreshold, kRansacMaxIters, kRansacConfidence, kRansacSeed, true, true);
            // 链式从 i 到 j 的映射：G[j]^{-1} * G[i]
            cv::Mat Hchain = invert3x3(G[j]) * G[i];
            double inlDiff = 0.0;
            for (size_t k = 0; k < pa.size(); ++k) {
                if (!direct.inlierMask[k]) continue;
                cv::Point2d pc = applyHomography(Hchain, pa[k]);
                cv::Point2d pd = applyHomography(direct.H, pa[k]);
                inlDiff += std::hypot(pc.x - pd.x, pc.y - pd.y);
            }
            inlDiff = direct.inliers > 0 ? inlDiff / direct.inliers : -1.0;
            double directErr = direct.inliers > 0 ? meanReprojError(pa, pb, Hchain, &direct.inlierMask) : -1.0;
            rows.push_back("view" + std::to_string(i + 1) + "-view" + std::to_string(j + 1) + "," + std::to_string(knn.size()) + "," +
                           std::to_string(ref.size()) + "," + std::to_string(direct.inliers) + "," + fmt(direct.inlierRatio, 4) + "," +
                           fmt(direct.meanReprojErr, 4) + "," + fmt(inlDiff, 4) + "," + fmt(directErr, 4));
        }
        writeCsv(joinPath(outDir, "chain_accumulation.csv"),
                 "frame_pair_nonadjacent,coarse_matches,refined_matches,direct_ransac_inliers,direct_inlier_ratio,direct_mean_err_px,chain_vs_direct_diff_on_direct_inliers_px,chain_H_reproj_err_on_direct_inliers", rows);
    }

    // 接缝放大观察与羽化对照
    {
        struct SeamSpec { int pairIdx; double yLo, yHi; const char* label; };
        std::vector<SeamSpec> specs = {
            {1, 0.25, 0.65, "R1 keyboard/screen seam"},
            {2, 0.00, 0.38, "R2 background pillar parallax"},
            {3, 0.30, 0.80, "R3 right desk seam"}
        };
        std::vector<cv::Rect> boxes;
        std::vector<std::string> labels;
        std::vector<double> mads, pairMads;
        for (const auto& sp : specs) {
            cv::Point c = pickSeamCenter(mSelf[sp.pairIdx], mSelf[sp.pairIdx + 1], sp.yLo, sp.yHi);
            int bw = 150, bh = 105;
            cv::Rect r(c.x - bw / 2, c.y - bh / 2, bw, bh);
            r.x = std::max(0, std::min(W - bw, r.x));
            r.y = std::max(0, std::min(H - bh, r.y));
            r.width = bw; r.height = bh;
            boxes.push_back(r);
            labels.push_back(std::string(sp.label));
            mads.push_back(boxOverlapMad(wSelf[sp.pairIdx], mSelf[sp.pairIdx], wSelf[sp.pairIdx + 1], mSelf[sp.pairIdx + 1], r));
            pairMads.push_back(overlapMeanAbsDiffGray(wSelf[sp.pairIdx], mSelf[sp.pairIdx], wSelf[sp.pairIdx + 1], mSelf[sp.pairIdx + 1]));
        }
        int scanY = boxes[0].y + boxes[0].height / 2;
        int scanX0 = boxes[0].x - 30;
        std::vector<double> profO = horizontalScanlineGray(panoOverwrite, scanY, scanX0, boxes[0].x + boxes[0].width + 30);
        std::vector<double> profF = horizontalScanlineGray(panoFeather, scanY, scanX0, boxes[0].x + boxes[0].width + 30);

        std::vector<std::string> rows;
        for (size_t i = 0; i < boxes.size(); ++i) {
            rows.push_back("R" + std::to_string(i + 1) + "," + labels[i] + ",box_x=" + std::to_string(boxes[i].x) + " box_y=" + std::to_string(boxes[i].y) + " w=" + std::to_string(boxes[i].width) + " h=" + std::to_string(boxes[i].height) + "," +
                           fmt(mads[i], 3) + "," + fmt(pairMads[i], 3));
        }
        writeCsv(joinPath(outDir, "seam_observation.csv"), "region,description,location,local_overlap_MAD_gray,pair_overlap_MAD_gray", rows);
        plotSeamAnalysis(outDir, panoOverwrite, panoFeather, boxes, labels, mads, profO, profF, scanX0, scanY);
    }

    writeCsv(joinPath(outDir, "canvas_summary.csv"),
             "item,value",
             {"canvas_width_px," + std::to_string(W),
              "canvas_height_px," + std::to_string(H),
              "translation_tx_px," + fmt(T.at<double>(0, 2), 4),
              "translation_ty_px," + fmt(T.at<double>(1, 2), 4),
              "reference_frame_index_1based," + std::to_string(kReferenceIndex + 1),
              "reference_file," + viewNames[kReferenceIndex]});
    std::cout << "[Final 3.4] Panorama (" << W << "x" << H << ") and seam analysis saved to " << outDir << std::endl;
}



int runSingleMode(const std::string& mode, const std::string& dataDir, const std::string& outDir) {
    if (mode == "trial0") runTrial0(dataDir, joinPath(outDir, "trials"));
    else if (mode == "trial1") runTrial1(dataDir, joinPath(outDir, "trials"));
    else if (mode == "trial2") runTrial2(dataDir, joinPath(outDir, "trials"));
    else if (mode == "trial3") runTrial3(dataDir, joinPath(outDir, "trials"));
    else if (mode == "trial4") runTrial4(dataDir, joinPath(outDir, "trials"));
    else if (mode == "final" || mode == "run") runQ3Final(dataDir, outDir);
    else return -1;
    return 0;
}

// 每轮在独立进程运行，使用 Unicode 可执行文件路径，不依赖命令行解释器。
DWORD runChild(const std::string& stage, const std::string& data, const std::string& output) {
    std::vector<wchar_t> path(32768);
    DWORD n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
    if (!n || n >= path.size()) throw std::runtime_error("Cannot locate executable");
    std::string args = "q3.exe " + stage;
    for (auto dir : {data, output}) {
        if (dir.empty() || dir.find('"') != std::string::npos)
            throw std::invalid_argument("Invalid directory name");
        if (dir.back() == '\\') dir += '.';
        args += " \"" + dir + "\"";
    }
    int len = MultiByteToWideChar(CP_ACP, 0, args.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> command(len);
    if (!len || !MultiByteToWideChar(CP_ACP, 0, args.c_str(), -1, command.data(), len))
        throw std::runtime_error("Cannot convert command arguments");
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(path.data(), command.data(), nullptr, nullptr, FALSE, 0,
                        nullptr, nullptr, &si, &pi))
        throw std::runtime_error("CreateProcess failed: " + std::to_string(GetLastError()));
    CloseHandle(pi.hThread);
    DWORD rc = 1;
    bool done = WaitForSingleObject(pi.hProcess, INFINITE) == WAIT_OBJECT_0 &&
                GetExitCodeProcess(pi.hProcess, &rc);
    CloseHandle(pi.hProcess);
    if (!done) throw std::runtime_error("Unable to get stage status");
    return rc;
}

int runStages(bool includeFinal, const std::string& data, const std::string& out) {
    ensureDirMain(out);
    std::vector<std::string> stages = {"trial0","trial1","trial2","trial3","trial4"};
    if (includeFinal) stages.push_back("final");
    std::ofstream log(joinPath(out, includeFinal ? "run_subprocess_log.txt" : "run_trials_log.txt"));
    if (!log) throw std::runtime_error("Cannot write stage log");
    for (const auto& stage : stages) {
        for (int attempt = 1; ; ++attempt) {
            std::cout << "[Q3] " << stage << " attempt " << attempt << std::endl;
            DWORD rc = runChild(stage, data, out);
            log << "stage=" << stage << " attempt=" << attempt << " rc=" << rc
                << " success=" << (rc == 0) << std::endl;
            if (!rc) break;
            std::cerr << stage << " failed: " << rc << std::endl;
            if (attempt == 3) return 4;
        }
    }
    std::cout << "[OK] Completed " << stages.size() << " stages." << std::endl;
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    std::string dataDir = argc > 2 ? argv[2] : "data/q3";
    std::string outDir = argc > 3 ? argv[3] : "results/q3";

    cv::setNumThreads(1);
    try {
        if (mode == "all" || mode == "trials") return runStages(mode == "all", dataDir, outDir);
        int rc = runSingleMode(mode, dataDir, outDir);
        if (rc != 0) {
            std::cerr << "Usage: q3.exe [all|trials|trial0..trial4|final] [dataDir] [outDir]" << std::endl;
            return 1;
        }
    } catch (const cv::Exception& ex) {
        std::cerr << "[OpenCV EXCEPTION] " << ex.what() << std::endl;
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << "[EXCEPTION] " << ex.what() << std::endl;
        return 3;
    }
    std::cout << "[OK] Q3 mode " << mode << " completed successfully." << std::endl;
    return 0;
}
