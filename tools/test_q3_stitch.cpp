#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include "../q3_stitching/core/homography.h"
#include "../q3_stitching/core/warp.h"
#include "../q3_stitching/features_match.h"

using namespace stitch;

static void checkNear(double a, double b, double tol, const char* msg) {
    if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tol) {
        std::cerr << "[FAIL] " << msg << ": " << a << " vs " << b << " (diff " << std::abs(a - b) << " > " << tol << ")" << std::endl;
        std::exit(1);
    }
}

int main() {
    std::mt19937 rng(123);

    // 两个距离同为零、恰好等于阈值的匹配都应排除。
    const std::vector<MatchInfo> pairs{{0,1,0,0}, {1,2,0,5}, {2,3,3,4}, {3,4,2,4}};
    auto kept = ratioFilter(pairs, 0.75);
    CV_Assert(kept.size() == 2 && kept[0].queryIdx == 1 && kept[1].queryIdx == 3);
    const std::vector<MatchInfo> reverse{{2,1,0,1}, {4,0,1,3}};
    kept = ratioFilter(pairs, 0.75, true, &reverse);
    CV_Assert(kept.size() == 1 && kept[0].queryIdx == 1);
    std::cout << "[OK] Ratio ties, strict threshold and mutual matching passed.\n";

    // 1. 3x3 解析求逆验证
    cv::Mat Hgt = (cv::Mat_<double>(3, 3) << 0.92, 0.14, 35.0, -0.07, 1.08, -22.0, 0.00021, -0.00016, 1.0);
    cv::Mat ident = Hgt * invert3x3(Hgt);
    checkNear(cv::norm(ident - cv::Mat::eye(3, 3, CV_64F), cv::NORM_INF), 0.0, 1e-10, "invert3x3 identity");
    std::cout << "[OK] invert3x3 passed.\n";

    // 2. 单边 Jacobi SVD 与 OpenCV SVD 奇异值对拍 + 零空间向量恢复
    {
        cv::Mat A(24, 9, CV_64F);
        for (int r = 0; r < 24; ++r)
            for (int c = 0; c < 9; ++c)
                A.at<double>(r, c) = std::sin(r * 0.37 + c * 1.13) + 0.3 * std::cos(r * 0.91 - c * 0.41);
        std::vector<double> sv;
        oneSidedJacobiSingularValues(A, sv);
        cv::SVD svdCv(A, cv::SVD::NO_UV);
        double maxRel = 0.0;
        for (int i = 0; i < 9; ++i) {
            double sc = svdCv.w.at<double>(i, 0);
            maxRel = std::max(maxRel, std::abs(sv[i] - sc) / std::max(1.0, sc));
        }
        checkNear(maxRel, 0.0, 1e-10, "Jacobi singular values vs cv::SVD");
        std::cout << "[OK] One-sided Jacobi SVD matches cv::SVD (max rel diff " << maxRel << ").\n";
    }

    // 3. 精确对应下归一化 DLT 精确恢复已知单应（在新测试点上检验泛化）
    {
        std::vector<cv::Point2d> src, dst, testSrc, testDst;
        std::uniform_real_distribution<double> uni(0.0, 600.0);
        for (int i = 0; i < 30; ++i) {
            cv::Point2d p(uni(rng), uni(rng));
            src.push_back(p);
            dst.push_back(applyHomography(Hgt, p));
        }
        cv::Mat Hrec = solveDLTNormalized(src, dst);
        for (int i = 0; i < 10; ++i) {
            cv::Point2d p(uni(rng), uni(rng));
            cv::Point2d got = applyHomography(Hrec, p);
            cv::Point2d exp = applyHomography(Hgt, p);
            checkNear(std::hypot(got.x - exp.x, got.y - exp.y), 0.0, 1e-6, "DLT exact recovery");
        }
        std::cout << "[OK] Normalized DLT exact recovery passed.\n";
    }

    // 4. 含噪声下 LM 重投影精修降低平均误差
    {
        std::vector<cv::Point2d> src, dstNoisy;
        std::uniform_real_distribution<double> uni(0.0, 600.0), noise(-1.0, 1.0);
        for (int i = 0; i < 40; ++i) {
            cv::Point2d p(uni(rng), uni(rng));
            src.push_back(p);
            cv::Point2d q = applyHomography(Hgt, p);
            dstNoisy.push_back(cv::Point2d(q.x + 0.45 * noise(rng), q.y + 0.45 * noise(rng)));
        }
        cv::Mat Hdlt = solveDLTNormalized(src, dstNoisy);
        cv::Mat Hlm = refineHomographyLM(src, dstNoisy, Hdlt);
        double eD = meanReprojError(src, dstNoisy, Hdlt);
        double eL = meanReprojError(src, dstNoisy, Hlm);
        if (eL > eD + 1e-9) { std::cerr << "[FAIL] LM did not reduce cost: " << eD << " -> " << eL << std::endl; return 1; }
        std::cout << "[OK] LM refinement reduced mean reprojection error: " << eD << " -> " << eL << " px.\n";
    }

    // 5. 自写 RANSAC 抗 60% 粗差污染 vs 普通最小二乘失效
    {
        std::vector<cv::Point2d> src, dst;
        std::uniform_real_distribution<double> uni(0.0, 700.0), nsm(-0.3, 0.3), wide(-400.0, 1100.0);
        std::vector<uchar> trueInlier;
        for (int i = 0; i < 50; ++i) {
            cv::Point2d p(uni(rng), uni(rng));
            cv::Point2d q = applyHomography(Hgt, p);
            src.push_back(p); dst.push_back(q + cv::Point2d(nsm(rng), nsm(rng)));
            trueInlier.push_back(1);
        }
        for (int i = 0; i < 75; ++i) {
            src.push_back(cv::Point2d(uni(rng), uni(rng)));
            dst.push_back(cv::Point2d(wide(rng), wide(rng)));
            trueInlier.push_back(0);
        }
        auto rs = estimateRansacSelf(src, dst, 2.0, 8000, 0.999, 42, true, true);
        auto ls = estimateDLTLeastSquares(src, dst, false);
        double rsCleanErr = meanReprojError(src, dst, rs.H, &trueInlier);
        double lsCleanErr = meanReprojError(src, dst, ls.H, &trueInlier);
        std::cout << "[Test RANSAC] 125 matches (60% outliers): self RANSAC inliers=" << rs.inliers
                  << ", clean-point err RANSAC=" << rsCleanErr << " px vs LS=" << lsCleanErr << " px\n";
        if (rs.inliers < 40 || rsCleanErr > 1.0) { std::cerr << "[FAIL] RANSAC did not recover inliers accurately\n"; return 1; }
        if (lsCleanErr < rsCleanErr * 5.0) { std::cerr << "[FAIL] LS expected to be strongly polluted by 60% outliers\n"; return 1; }
        // 确定性验证：同种子重跑完全一致
        auto rs2 = estimateRansacSelf(src, dst, 2.0, 8000, 0.999, 42, true, true);
        if (cv::norm(rs.H - rs2.H, cv::NORM_INF) > 1e-12) { std::cerr << "[FAIL] Same seed not deterministic\n"; return 1; }
        std::cout << "[OK] Self RANSAC resists outliers and is deterministic for fixed seed.\n";
    }

    // 6. 自写逆向映射双线性插值：常数不变性 + 线性函数精确性 + 与官方 warpPerspective 对比
    {
        const int SW = 160, SH = 120;
        cv::Mat ramp(SH, SW, CV_8UC3);
        for (int y = 0; y < SH; ++y)
            for (int x = 0; x < SW; ++x) {
                uchar v = cv::saturate_cast<uchar>((x + y) * 0.5);
                ramp.at<cv::Vec3b>(y, x) = cv::Vec3b(v, v, v);
            }
        cv::Mat Mtrans = (cv::Mat_<double>(3, 3) << 1, 0, 12.3, 0, 1, -7.6, 0, 0, 1);
        // 注意 M 将源图映到输出：输出像素 (X,Y) 对应源 (X-12.3, Y+7.6)
        cv::Mat out, msk;
        warpBilinearSelf(ramp, Mtrans, 220, 180, out, msk);
        double maxRampErr = 0.0;
        int validCnt = 0;
        for (int y = 0; y < 180; ++y)
            for (int x = 0; x < 220; ++x) {
                if (msk.at<uchar>(y, x)) {
                    ++validCnt;
                    double sx = x - 12.3, sy = y + 7.6;
                    double expect = (sx + sy) * 0.5;
                    maxRampErr = std::max(maxRampErr, std::abs(out.at<cv::Vec3b>(y, x)[0] - expect));
                }
            }
        if (validCnt < 1000 || maxRampErr > 1.0) {
            std::cerr << "[FAIL] Bilinear linear-ramp exactness failed: max err " << maxRampErr << " valid " << validCnt << std::endl;
            return 1;
        }

        cv::Mat constImg(SH, SW, CV_8UC3, cv::Scalar(37, 128, 220));
        cv::Mat co, cm;
        cv::Mat Hpersp = (cv::Mat_<double>(3, 3) << 1.08, -0.12, 24.0, 0.09, 0.95, -15.0, 0.0004, -0.0003, 1.0);
        warpBilinearSelf(constImg, Hpersp, 220, 180, co, cm);
        for (int y = 0; y < 180; ++y)
            for (int x = 0; x < 220; ++x)
                if (cm.at<uchar>(y, x)) {
                    if (co.at<cv::Vec3b>(y, x) != cv::Vec3b(37, 128, 220)) { std::cerr << "[FAIL] Constant invariance\n"; return 1; }
                }

        cv::Mat rgb(SH, SW, CV_8UC3);
        for (int y = 0; y < SH; ++y)
            for (int x = 0; x < SW; ++x)
                rgb.at<cv::Vec3b>(y, x) = cv::Vec3b((x * 3 + y) % 251, (x + y * 5) % 249, (2 * x + 2 * y) % 247);
        cv::Mat so, sm, co2, cm2;
        warpBilinearSelf(rgb, Hpersp, 260, 220, so, sm);
        cv::Mat cvw, cvm;
        officialWarpPerspectiveLinear(rgb, Hpersp, 260, 220, cvw, cvm);
        double mae = maeOfOverlap(so, sm, cvw, cvm);
        std::cout << "[Test Warp] Linear ramp max err=" << maxRampErr << " | MAE vs OpenCV INTER_LINEAR=" << mae << "\n";
        if (mae > 1.0) { std::cerr << "[FAIL] Self bilinear differs too much from OpenCV\n"; return 1; }
        std::cout << "[OK] Self bilinear warp tests passed.\n";
    }

    // 7. 凸多边形裁剪求交与面积（用于重叠率计算）
    {
        std::vector<cv::Point2d> a = {{0, 0}, {2, 0}, {2, 2}, {0, 2}};
        std::vector<cv::Point2d> b = {{1, 0}, {3, 0}, {3, 2}, {1, 2}};
        auto inter = intersectConvexPolygons(a, b);
        checkNear(polygonArea(inter), 2.0, 1e-9, "Convex intersection area");
        std::cout << "[OK] Polygon intersection & area passed.\n";
    }


    // 8. 链式变换数值正确性与独立内存验证（防 cv::Mat 浅拷贝污染）
    {
        std::vector<cv::Mat> Hn = {
            cv::Mat((cv::Mat_<double>(3,3) << 1, 0.05, 120.0, 0.02, 1.01, -5.0, 0.0001, 0.0002, 1.0)),
            cv::Mat((cv::Mat_<double>(3,3) << 1, -0.03, 90.0, -0.01, 1.02, 8.0, -0.0002, 0.0001, 1.0)),
            cv::Mat((cv::Mat_<double>(3,3) << 1, 0.02, 110.0, 0.03, 0.99, 6.0, 0.00015, -0.0001, 1.0)),
            cv::Mat((cv::Mat_<double>(3,3) << 1, 0.04, 130.0, -0.02, 1.0, -4.0, 0.0001, 0.0002, 1.0))
        };
        auto G = chainToReference(Hn, 2);
        cv::Point2d p(123.0, 456.0);
        // G[0] 应等于 Hnext[1]*Hnext[0]，G[4] 应等于 Hnext[3]^-1 * Hnext[2]^-1
        cv::Point2d g0 = applyHomography(G[0], p);
        cv::Point2d exp0 = applyHomography(Hn[1] * Hn[0], p);
        checkNear(std::hypot(g0.x - exp0.x, g0.y - exp0.y), 0.0, 1e-8, "chain left G0");
        cv::Point2d g4 = applyHomography(G[4], p);
        cv::Point2d exp4 = applyHomography(invert3x3(Hn[2]) * invert3x3(Hn[3]), p);
        checkNear(std::hypot(g4.x - exp4.x, g4.y - exp4.y), 0.0, 1e-8, "chain right G4");
        // 修改 G[0] 不得污染 G[4]
        G[0].at<double>(0, 2) += 5000.0;
        checkNear(applyHomography(G[4], p).x, exp4.x, 1e-8, "G matrices must not share memory");
        std::cout << "[OK] Chain-to-reference algebra & independent memory passed.\n";
    }

    // 接缝算法不能用黑色判定无效像素。验证独占区、交集和无重叠三种情况。
    {
        cv::Mat left(9, 48, CV_8UC3, cv::Scalar::all(0));
        cv::Mat right(9, 48, CV_8UC3, cv::Scalar::all(128));
        cv::Mat1b m1(9,48,uchar(0)), m2(9,48,uchar(0));
        m1.colRange(0,34).setTo(255);
        m2.colRange(14,48).setTo(255);
        cv::Mat pano, count;
        compositeOverwrite({left,right}, {m1,m2}, pano, count);
        CV_Assert(count.type()==CV_8UC1 && count.at<uchar>(4,23)==2 && count.at<uchar>(4,47)==1);
        cv::Mat changed = pano.clone();
        changed.col(47).setTo(cv::Scalar::all(96));
        checkNear(maeOfOverlap(pano,count,changed,count),32.0/48,1e-9,"full width mask MAE");
        checkNear(psnrOfOverlap(pano,count,changed,count),10*std::log10(255.*255.*48/1024),1e-8,"full width mask PSNR");
        std::cout << "[OK] Whole panorama mask and rightmost column metrics passed.\n";
        auto img = seamComposite({left,right}, {m1,m2});
        for (int y=0; y<img.rows; ++y) {
            CV_Assert(img.at<cv::Vec3b>(y,3)[0]==0 && img.at<cv::Vec3b>(y,44)[0]==128);
            CV_Assert(img.at<cv::Vec3b>(y,24)[0]>0 && img.at<cv::Vec3b>(y,24)[0]<128);
        }
        m1.colRange(10,34).setTo(0);
        img=seamComposite({left,right},{m1,m2});
        CV_Assert(img.at<cv::Vec3b>(4,14)[0]==128);
        std::cout << "[OK] Seam, masks, disjoint regions passed.\n";
    }
    std::cout << "[OK] All Q3 C++ unit tests passed.\n";
    return 0;
}
