#include "plot_q2.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core/utils/filesystem.hpp>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <iostream>

using std::cout;
using std::cerr;
using std::endl;
using std::ofstream;
using std::string;

int runQ2_1() {
    const std::string dir = "results/q2_1/";
    cv::Mat1b src = cv::imread("data/q2/building.png", cv::IMREAD_GRAYSCALE);
    if (src.empty()) {
        std::cerr << "Cannot read data/q2/building.png. Run from project root.\n";
        return 1;
    }
    cv::utils::fs::createDirectories(dir);
    const int k = 7;
    const double sigma = 1.0, low = 50, high = 100;
    Image image;
    src.convertTo(image, CV_64F);
    Image smooth = edge::gaussianSmooth(image, k, sigma);
    edge::Gradient grad = edge::sobelGradient(smooth);
    edge::Result four = edge::detect(grad, low, high, false);
    edge::Result interp = edge::detect(grad, low, high, true);
    plotQ2_1(dir, src, smooth, grad, four, interp);

    std::ofstream csv(dir + "summary.csv");
    csv << "method,k,sigma,low,high,nms_pixels,strong,weak,linked_weak,edge_pixels,edge_ratio\n";
    auto record = [&](const char* name, const edge::Result& r) {
        int strong = cv::countNonZero(r.labels == edge::Strong);
        int weak = cv::countNonZero(r.labels == edge::Weak);
        int total = cv::countNonZero(r.edges);
        csv << name << ',' << k << ',' << sigma << ',' << low << ',' << high << ','
            << cv::countNonZero(r.nms) << ',' << strong << ',' << weak << ','
            << total-strong << ',' << total << ',' << double(total)/src.total() << '\n';
        std::cout << name << ": " << strong << " strong + " << total-strong << " linked weak = " << total << '\n';
    };
    record("four", four);
    record("interp", interp);
    csv.close();
    if (!csv) {
        std::cerr << "Cannot write " << dir << "summary.csv\n";
        return 1;
    }
    return 0;
}

int runQ2_2() {
    const std::string dir = "results/q2_2/";
    cv::utils::fs::createDirectories(dir);

    // 同一幅图内自实现 Canny 与官方 Canny 严格同高斯核、同阈值（官方吃同一张平滑图并开 L2）；
    // 两图阈值比例均为 1:2，遥感图对比度低故绝对阈值按对比度比例下调。
    struct Scene {
        string tag, file;
        edge::CompareParams params;
        std::vector<cv::Rect> rois;
    };
    edge::CompareParams pb, pp;
    pb.low = 50; pb.high = 100; pb.sobelThreshold = 180; pb.logGate = 60;
    pp.low = 35; pp.high = 70; pp.sobelThreshold = 85; pp.logGate = 42;
    std::vector<Scene> scenes = {
        {"building", "data/q2/building.png", pb,
         {cv::Rect(295, 96, 112, 84), cv::Rect(520, 360, 112, 84)}},
        {"pan_town", "data/q2/pan_town.png", pp,
         {cv::Rect(256, 153, 112, 84), cv::Rect(150, 330, 112, 84)}},
    };

    ofstream csv(dir + "summary.csv");
    csv << "image,method,k,sigma,low,high,min_diff,gate,edge_pixels,edge_ratio,"
           "iou,precision,recall,precision_1px,recall_1px,small_fragments\n";

    for (const Scene& s : scenes) {
        cv::Mat1b src = cv::imread(s.file, cv::IMREAD_GRAYSCALE);
        if (src.empty()) {
            cerr << "Cannot read " << s.file << '\n';
            return 1;
        }
        const edge::CompareParams& p = s.params;
        Image image, smooth, logImg;
        src.convertTo(image, CV_64F);
        smooth = edge::gaussianSmooth(image, p.k, p.sigma);
        cv::Mat1b smooth8;
        smooth.convertTo(smooth8, CV_8U);  // 官方 Canny 只接受 8 位输入

        edge::Gradient gradRaw = edge::sobelGradient(image);
        edge::Gradient gradSmooth = edge::sobelGradient(smooth);
        logImg = edge::laplacianOfGaussian(image, p.logK, p.logSigma);

        edge::CompareResult r;
        // 1. 一阶 Sobel 梯度幅值单阈值
        r.sobel = edge::binaryAbove(gradRaw.magnitude, p.sobelThreshold);
        // 2. 二阶 LoG + 自写过零点（同时输出不加梯度门限的对照）
        r.logNoGate = edge::zeroCrossing(logImg, p.logMinDiff, gradSmooth.magnitude, 0.0);
        r.logEdges = edge::zeroCrossing(logImg, p.logMinDiff, gradSmooth.magnitude, p.logGate);
        // 3. 自实现 Canny（四方向为主，亚像素作为延伸参考）
        r.cannyFour = edge::detect(gradSmooth, p.low, p.high, false).edges;
        r.cannyInterp = edge::detect(gradSmooth, p.low, p.high, true).edges;
        // 附加诊断：把官方实际吃到的 8 位平滑图喂回自实现 Canny，分离 8 位量化误差
        Image smooth8F;
        smooth8.convertTo(smooth8F, CV_64F);
        r.selfU8In = edge::detect(edge::sobelGradient(smooth8F), p.low, p.high, false).edges;
        // 4. OpenCV 官方 Canny（主基准同高斯平滑、同阈值、L2）
        r.cannyCv = edge::officialCanny(smooth8, p.low, p.high, true);
        r.cannyCvL1 = edge::officialCanny(smooth8, p.low, p.high, false);
        r.cannyCvRaw = edge::officialCanny(src, p.rawScale*p.low, p.rawScale*p.high, true);

        auto writeRow = [&](const string& method, const cv::Mat1b& e, double k, double sigma,
                            double low, double high, double minDiff, double gate) {
            edge::Metrics m = edge::compareEdges(e, r.cannyCv, 4);
            csv << s.tag << ',' << method << ',' << k << ',' << sigma << ',' << low << ',' << high << ','
                << minDiff << ',' << gate << ',' << m.edgePixels << ',' << m.edgeRatio << ','
                << m.iou << ',' << m.precision << ',' << m.recall << ','
                << m.precision1px << ',' << m.recall1px << ',' << m.smallFragments << '\n';
            cout << s.tag << " | " << method << ": edges=" << m.edgePixels
                 << " ratio=" << m.edgeRatio << " IoU=" << m.iou
                 << " P=" << m.precision << " R=" << m.recall
                 << " P1px=" << m.precision1px << " R1px=" << m.recall1px
                 << " frag=" << m.smallFragments << '\n';
        };
        writeRow("sobel_single", r.sobel, 3, 0, p.sobelThreshold, p.sobelThreshold, 0, 0);
        writeRow("log_zc_gate", r.logEdges, p.logK, p.logSigma, 0, 0, p.logMinDiff, p.logGate);
        writeRow("log_zc_no_gate", r.logNoGate, p.logK, p.logSigma, 0, 0, p.logMinDiff, 0);
        writeRow("self_canny_four", r.cannyFour, p.k, p.sigma, p.low, p.high, 0, 0);
        writeRow("self_canny_interp", r.cannyInterp, p.k, p.sigma, p.low, p.high, 0, 0);
        writeRow("self_canny_u8_smooth", r.selfU8In, p.k, p.sigma, p.low, p.high, 0, 0);
        writeRow("cv_canny_matched_l2", r.cannyCv, p.k, p.sigma, p.low, p.high, 0, 0);
        writeRow("cv_canny_l1", r.cannyCvL1, p.k, p.sigma, p.low, p.high, 0, 0);
        writeRow("cv_canny_raw", r.cannyCvRaw, 0, 0, p.rawScale*p.low, p.rawScale*p.high, 0, 0);

        // 两两 IoU 矩阵，方便拆解自实现与官方差异的来源
        std::vector<std::pair<string, cv::Mat1b>> variants = {
            {"self_four", r.cannyFour}, {"self_interp", r.cannyInterp},
            {"self_u8_smooth", r.selfU8In}, {"cv_matched_l2", r.cannyCv},
            {"cv_l1", r.cannyCvL1}, {"cv_raw", r.cannyCvRaw}
        };
        ofstream pw(dir + s.tag + "_pairwise_iou.csv");
        pw << "method";
        for (auto& v : variants) pw << ',' << v.first;
        pw << '\n';
        for (auto& a : variants) {
            pw << a.first;
            for (auto& b : variants) pw << ',' << edge::compareEdges(a.second, b.second).iou;
            pw << '\n';
        }
        pw.close();

        plotQ2_2(dir, s.tag, src, logImg, p, r, s.rois);
    }
    csv.close();
    if (!csv) {
        cerr << "Cannot write summary.csv in " << dir << '\n';
        return 1;
    }
    return 0;
}

int oddKernelSize(double sigma) {
    // 让核宽覆盖约 ±3σ（6σ），并保证为奇数以便中心对称。
    int k = int(std::ceil(6.0 * sigma - 1e-9));
    if (k % 2 == 0) ++k;
    return std::max(3, k);
}

int runQ2_3() {
    const std::string dir = "results/q2_3/";
    cv::utils::fs::createDirectories(dir);

    // 无噪基准：与原图 building.png 在统一基准参数（sigma=1.0, K=7, 50/100, 四方向 NMS）下的自实现 Canny 一致
    cv::Mat1b cleanSrc = cv::imread("data/q2/building.png", cv::IMREAD_GRAYSCALE);
    cv::Mat1b src15 = cv::imread("data/q2/building_noise_s15.png", cv::IMREAD_GRAYSCALE);
    cv::Mat1b src30 = cv::imread("data/q2/building_noise_s30.png", cv::IMREAD_GRAYSCALE);
    if (cleanSrc.empty() || src15.empty() || src30.empty()) {
        cerr << "Cannot read clean or noisy q2 images.\n";
        return 1;
    }
    Image cleanF;
    cleanSrc.convertTo(cleanF, CV_64F);
    cv::Mat1b cleanRef = edge::detect(edge::sobelGradient(edge::gaussianSmooth(cleanF, 7, 1.0)), 50, 100, false).edges;

    // 实验 1：固定阈值比例 1:2（T_L=50, T_H=100），扫描高斯平滑标准差 sigma
    const double sigmas[] = {0.8, 1.0, 1.5, 2.0, 3.0, 5.0};
    const int nSig = int(sizeof(sigmas) / sizeof(sigmas[0]));
    std::vector<SigmaTrial> s15, s30;
    std::ofstream csvSigma(dir + "sigma_summary.csv");
    csvSigma << std::fixed << std::setprecision(6);
    csvSigma << "noise_sigma,k,sigma,low,high,edge_pixels,edge_ratio,iou,precision,recall,"
                "fp_pixels,fn_pixels,small_fragments,mean_offset_px,within_2px_ratio\n";

    auto runSigma = [&](double noiseSigma, const cv::Mat1b& src, std::vector<SigmaTrial>& out) {
        Image im;
        src.convertTo(im, CV_64F);
        for (double sigma : sigmas) {
            int k = oddKernelSize(sigma);
            Image smooth = edge::gaussianSmooth(im, k, sigma);
            cv::Mat1b e = edge::detect(edge::sobelGradient(smooth), 50, 100, false).edges;
            edge::Metrics m = edge::compareEdges(e, cleanRef, 4);
            edge::OffsetStats off = edge::measureOffset(e, cleanRef, 3.0);

            SigmaTrial t;
            t.sigma = sigma; t.k = k;
            t.iou = m.iou; t.ratio = m.edgeRatio; t.meanOffset = off.meanOffsetPx;
            t.within2 = off.within2pxRatio; t.edgePixels = m.edgePixels;
            t.fp = m.fpPixels; t.fn = m.fnPixels; t.fragments = m.smallFragments;
            t.edges = e;
            out.push_back(t);

            csvSigma << noiseSigma << ',' << k << ',' << sigma << ',' << 50 << ',' << 100 << ','
                     << m.edgePixels << ',' << m.edgeRatio << ',' << m.iou << ',' << m.precision << ',' << m.recall << ','
                     << m.fpPixels << ',' << m.fnPixels << ',' << m.smallFragments << ','
                     << off.meanOffsetPx << ',' << off.within2pxRatio << '\n';
            cout << "sigma_exp noise=" << noiseSigma << " smooth=" << sigma << " K=" << k
                 << ": IoU=" << m.iou << " P=" << m.precision << " R=" << m.recall
                 << " FP=" << m.fpPixels << " FN=" << m.fnPixels
                 << " off=" << off.meanOffsetPx << " frag=" << m.smallFragments << '\n';
        }
    };
    runSigma(15, src15, s15);
    runSigma(30, src30, s30);

    // 补充输出各平滑尺度下梯度幅值分位数统计，用于解释固定阈值在大 sigma 时的漏检原因
    std::ofstream csvGrad(dir + "gradient_scale_stats.csv");
    csvGrad << std::fixed << std::setprecision(4);
    csvGrad << "source,sigma,p50,p95,p98,p98_ratio_to_sigma1\n";
    auto calcGradStats = [&](const char* srcName, const cv::Mat1b& src) {
        Image im;
        src.convertTo(im, CV_64F);
        double p50s[nSig], p95s[nSig], p98s[nSig], p98Base = 1.0;
        for (int i = 0; i < nSig; ++i) {
            double sigma = sigmas[i];
            Image smooth = edge::gaussianSmooth(im, oddKernelSize(sigma), sigma);
            Image mag = edge::sobelGradient(smooth).magnitude;
            std::vector<double> vals;
            vals.reserve(mag.total());
            for (int y = 0; y < mag.rows; ++y)
                for (int x = 0; x < mag.cols; ++x) vals.push_back(mag(y, x));
            std::sort(vals.begin(), vals.end());
            auto pct = [&](double q) {
                double pos = q * double(vals.size() - 1);
                size_t lo = size_t(std::floor(pos)), hi = size_t(std::ceil(pos));
                return vals[lo] + (vals[hi] - vals[lo]) * (pos - double(lo));
            };
            p50s[i] = pct(0.50); p95s[i] = pct(0.95); p98s[i] = pct(0.98);
            if (std::abs(sigma - 1.0) < 1e-9) p98Base = p98s[i];
        }
        for (int i = 0; i < nSig; ++i)
            csvGrad << srcName << ',' << sigmas[i] << ',' << p50s[i] << ',' << p95s[i] << ','
                    << p98s[i] << ',' << p98s[i] / p98Base << '\n';
    };
    calcGradStats("clean", cleanSrc);
    calcGradStats("s15", src15);
    calcGradStats("s30", src30);
    csvGrad.close();

    csvSigma.close();

    // 实验 2：固定平滑标准差（自动取实验 1 两幅含噪图平均 IoU 最高的 sigma），对比多组高低阈值与三种策略
    double fixedSigma = sigmas[0], bestAvg = -1;
    for (int i = 0; i < nSig; ++i) {
        double avg = 0.5 * (s15[i].iou + s30[i].iou);
        if (avg > bestAvg) { bestAvg = avg; fixedSigma = sigmas[i]; }
    }
    const int fixedK = oddKernelSize(fixedSigma);
    cout << "Experiment 2 fixed smooth sigma=" << fixedSigma << " (K=" << fixedK << ")\n";

    const std::vector<std::pair<double, double>> pairs = {
        {20, 40}, {35, 70}, {50, 100}, {75, 150}, {100, 200},
        {30, 90}, {50, 75}
    };
    std::ofstream csvTh(dir + "threshold_summary.csv");
    csvTh << std::fixed << std::setprecision(6);
    csvTh << "noise_sigma,fixed_sigma,fixed_k,low,high,strategy,edge_pixels,edge_ratio,"
             "iou,precision,recall,fp_pixels,fn_pixels,small_fragments\n";

    auto runTh = [&](double noiseSigma, const cv::Mat1b& src, std::vector<StrategyTrial>& gridOut) {
        Image im;
        src.convertTo(im, CV_64F);
        Image smooth = edge::gaussianSmooth(im, fixedK, fixedSigma);
        edge::Gradient grad = edge::sobelGradient(smooth);
        for (auto pr : pairs) {
            double low = pr.first, high = pr.second;
            edge::Result r = edge::detect(grad, low, high, false);
            cv::Mat1b strongOnly, lowOnly;
            cv::compare(r.labels, cv::Scalar(edge::Strong), strongOnly, cv::CMP_EQ);
            cv::compare(r.labels, cv::Scalar(0), lowOnly, cv::CMP_NE);

            edge::Metrics mS = edge::compareEdges(strongOnly, cleanRef, 4);
            edge::Metrics mL = edge::compareEdges(lowOnly, cleanRef, 4);
            edge::Metrics mB = edge::compareEdges(r.edges, cleanRef, 4);

            const char* names[3] = {"strong_only", "low_threshold_only", "double_bfs"};
            const edge::Metrics* ms[3] = {&mS, &mL, &mB};
            for (int k = 0; k < 3; ++k) {
                csvTh << noiseSigma << ',' << fixedSigma << ',' << fixedK << ',' << low << ',' << high << ','
                      << names[k] << ',' << ms[k]->edgePixels << ',' << ms[k]->edgeRatio << ','
                      << ms[k]->iou << ',' << ms[k]->precision << ',' << ms[k]->recall << ','
                      << ms[k]->fpPixels << ',' << ms[k]->fnPixels << ',' << ms[k]->smallFragments << '\n';
            }
            cout << "th_exp noise=" << noiseSigma << " (" << low << "/" << high << "):"
                 << " IoU S/L/B=" << mS.iou << "/" << mL.iou << "/" << mB.iou
                 << " FP S/L/B=" << mS.fpPixels << "/" << mL.fpPixels << "/" << mB.fpPixels
                 << " FN S/L/B=" << mS.fnPixels << "/" << mL.fnPixels << "/" << mB.fnPixels << '\n';

            StrategyTrial t;
            t.low = low; t.high = high;
            t.strongOnly = strongOnly; t.lowOnly = lowOnly; t.bfs = r.edges;
            t.iouStrong = mS.iou; t.iouLow = mL.iou; t.iouBfs = mB.iou;
            t.rStrong = mS.recall; t.rLow = mL.recall; t.rBfs = mB.recall;
            t.fpStrong = mS.fpPixels; t.fpLow = mL.fpPixels; t.fpBfs = mB.fpPixels;
            t.fnStrong = mS.fnPixels; t.fnLow = mL.fnPixels; t.fnBfs = mB.fnPixels;
            if (std::abs(high - 2.0 * low) < 1e-6) gridOut.push_back(t);
        }
    };
    std::vector<StrategyTrial> t15, t30;
    runTh(15, src15, t15);
    runTh(30, src30, t30);
    csvTh.close();

    plotQ2_3(dir, cleanSrc, cleanRef, src15, s15, src30, s30, t15, t30);
    if (!csvSigma || !csvTh) {
        cerr << "Failed to write 2.3 csv files.\n";
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    string mode = argc > 1 ? argv[1] : "all";
    if (mode == "q2_1") return runQ2_1();
    if (mode == "q2_2") return runQ2_2();
    if (mode == "q2_3") return runQ2_3();
    if (mode == "all") {
        if (int r = runQ2_1()) return r;
        if (int r = runQ2_2()) return r;
        return runQ2_3();
    }
    std::cerr << "Usage: build/q2.exe [q2_1 | q2_2 | q2_3 | all]\n";
    return 1;
}
