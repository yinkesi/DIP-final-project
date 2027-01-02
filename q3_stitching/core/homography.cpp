#include "homography.h"


#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace stitch {
namespace {

// 计算点集质心
cv::Point2d centroidOf(const std::vector<cv::Point2d>& pts) {
    cv::Point2d c(0.0, 0.0);
    for (const auto& p : pts) c += p;
    return c * (1.0 / static_cast<double>(pts.size()));
}

// 带部分主元的高斯消元法求解 Ax = b（A 为 n x n，b 为 n x 1）
bool solveLinearGauss(cv::Mat A, cv::Mat b, cv::Mat& x) {
    const int n = A.rows;
    CV_Assert(A.cols == n && b.rows == n && b.cols == 1);
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double best = std::abs(A.at<double>(k, k));
        for (int i = k + 1; i < n; ++i) {
            double v = std::abs(A.at<double>(i, k));
            if (v > best) { best = v; piv = i; }
        }
        if (best < 1e-15) return false;
        if (piv != k) {
            for (int j = k; j < n; ++j) std::swap(A.at<double>(k, j), A.at<double>(piv, j));
            std::swap(b.at<double>(k, 0), b.at<double>(piv, 0));
        }
        for (int i = k + 1; i < n; ++i) {
            double f = A.at<double>(i, k) / A.at<double>(k, k);
            for (int j = k; j < n; ++j) A.at<double>(i, j) -= f * A.at<double>(k, j);
            b.at<double>(i, 0) -= f * b.at<double>(k, 0);
        }
    }
    x.create(n, 1, CV_64F);
    for (int i = n - 1; i >= 0; --i) {
        double s = b.at<double>(i, 0);
        for (int j = i + 1; j < n; ++j) s -= A.at<double>(i, j) * x.at<double>(j, 0);
        x.at<double>(i, 0) = s / A.at<double>(i, i);
    }
    return true;
}

double reprojectionErrorAt(const cv::Mat& H, const cv::Point2d& s, const cv::Point2d& d) {
    double den = H.at<double>(2, 0) * s.x + H.at<double>(2, 1) * s.y + H.at<double>(2, 2);
    if (std::abs(den) < 1e-15) return 1e12;
    double u = (H.at<double>(0, 0) * s.x + H.at<double>(0, 1) * s.y + H.at<double>(0, 2)) / den;
    double v = (H.at<double>(1, 0) * s.x + H.at<double>(1, 1) * s.y + H.at<double>(1, 2)) / den;
    double dx = u - d.x, dy = v - d.y;
    return std::sqrt(dx * dx + dy * dy);
}

// 判断四点样本是否退化（三点以上近似共线时不适合直接求解单应）
bool isDegenerateSample(const std::vector<cv::Point2d>& s, const std::vector<cv::Point2d>& d) {
    auto tooCollinear = [](const std::vector<cv::Point2d>& p) {
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                for (int k = j + 1; k < 4; ++k) {
                    double area2 = std::abs((p[j].x - p[i].x) * (p[k].y - p[i].y) -
                                            (p[j].y - p[i].y) * (p[k].x - p[i].x));
                    if (area2 < 1.0) return true;
                }
            }
        }
        return false;
    };
    return tooCollinear(s) || tooCollinear(d);
}

std::vector<double> reprojErrors(const std::vector<cv::Point2d>& src,
                                 const std::vector<cv::Point2d>& dst, const cv::Mat& H,
                                 const std::vector<uchar>* mask) {
    std::vector<double> errs;
    errs.reserve(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        if (mask && !(*mask)[i]) continue;
        errs.push_back(reprojectionErrorAt(H, src[i], dst[i]));
    }
    return errs;
}

// 手写最小二乘归一化 DLT 内部求解（假设输入点已完成归一化）
// 每对对应点按齐次叉积写 3 行（第 3 行与前两行线性相关但保持对称性），
// 保证最小四点样本也是 12x9 高矩阵，满足单边 Jacobi SVD 列正交化要求。
cv::Mat solveDLTRawNormalized(const std::vector<cv::Point2d>& sn,
                              const std::vector<cv::Point2d>& dn) {
    const int n = static_cast<int>(sn.size());
    cv::Mat A(3 * n, 9, CV_64F);
    std::fill_n(A.ptr<double>(), A.total(), 0.0);
    for (int i = 0; i < n; ++i) {
        double x = sn[i].x, y = sn[i].y, u = dn[i].x, v = dn[i].y;
        double* r1 = A.ptr<double>(3 * i);
        double* r2 = A.ptr<double>(3 * i + 1);
        double* r3 = A.ptr<double>(3 * i + 2);
        r1[0] = x; r1[1] = y; r1[2] = 1.0; r1[6] = -u * x; r1[7] = -u * y; r1[8] = -u;
        r2[3] = x; r2[4] = y; r2[5] = 1.0; r2[6] = -v * x; r2[7] = -v * y; r2[8] = -v;
        r3[0] = -v * x; r3[1] = -v * y; r3[2] = -v; r3[3] = u * x; r3[4] = u * y; r3[5] = u;
    }
    cv::Mat h(9, 1, CV_64F);
    smallestRightSingularVector(A, h);
    cv::Mat Hn = (cv::Mat_<double>(3, 3) <<
                  h.at<double>(0, 0), h.at<double>(1, 0), h.at<double>(2, 0),
                  h.at<double>(3, 0), h.at<double>(4, 0), h.at<double>(5, 0),
                  h.at<double>(6, 0), h.at<double>(7, 0), h.at<double>(8, 0));
    double s = std::abs(Hn.at<double>(2, 2)) > 1e-12 ? Hn.at<double>(2, 2) : cv::norm(Hn);
    if (s > 0.0) Hn /= s;
    return Hn;
}

}  // namespace

cv::Point2d applyHomography(const cv::Mat& H, const cv::Point2d& p) {
    if (H.empty() || H.rows != 3 || H.cols != 3) return p;
    double den = H.at<double>(2, 0) * p.x + H.at<double>(2, 1) * p.y + H.at<double>(2, 2);
    double inv = std::abs(den) < 1e-15 ? 0.0 : 1.0 / den;
    return cv::Point2d((H.at<double>(0, 0) * p.x + H.at<double>(0, 1) * p.y + H.at<double>(0, 2)) * inv,
                       (H.at<double>(1, 0) * p.x + H.at<double>(1, 1) * p.y + H.at<double>(1, 2)) * inv);
}

std::vector<cv::Point2d> applyHomography(const cv::Mat& H, const std::vector<cv::Point2d>& pts) {
    std::vector<cv::Point2d> out(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) out[i] = applyHomography(H, pts[i]);
    return out;
}

cv::Mat invert3x3(const cv::Mat& H) {
    CV_Assert(H.rows == 3 && H.cols == 3);
    cv::Mat m;
    H.convertTo(m, CV_64F);
    if (!cv::checkRange(m, true)) return cv::Mat();
    double h[3][3];
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) h[r][c] = m.at<double>(r, c);
    double o[3][3];
    o[0][0] = h[1][1] * h[2][2] - h[1][2] * h[2][1];
    o[0][1] = h[0][2] * h[2][1] - h[0][1] * h[2][2];
    o[0][2] = h[0][1] * h[1][2] - h[0][2] * h[1][1];
    o[1][0] = h[1][2] * h[2][0] - h[1][0] * h[2][2];
    o[1][1] = h[0][0] * h[2][2] - h[0][2] * h[2][0];
    o[1][2] = h[0][2] * h[1][0] - h[0][0] * h[1][2];
    o[2][0] = h[1][0] * h[2][1] - h[1][1] * h[2][0];
    o[2][1] = h[0][1] * h[2][0] - h[0][0] * h[2][1];
    o[2][2] = h[0][0] * h[1][1] - h[0][1] * h[1][0];
    double det = h[0][0] * o[0][0] + h[0][1] * o[1][0] + h[0][2] * o[2][0];
    if (!std::isfinite(det) || std::abs(det) < 1e-12) return cv::Mat();
    cv::Mat inv(3, 3, CV_64F);
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) inv.at<double>(r, c) = o[r][c] / det;
    return inv;
}

cv::Mat invertSimilarity3x3(const cv::Mat& T) {
    return invert3x3(T);
}

// Hartley 归一化：平移质心到原点，缩放使平均点到原点距离为 sqrt(2)
cv::Mat computeNormalization(const std::vector<cv::Point2d>& pts) {
    CV_Assert(!pts.empty());
    cv::Point2d c = centroidOf(pts);
    double meanDist = 0.0;
    for (const auto& p : pts) meanDist += std::hypot(p.x - c.x, p.y - c.y);
    meanDist /= static_cast<double>(pts.size());
    double s = meanDist > 1e-12 ? (std::sqrt(2.0) / meanDist) : 1.0;
    return (cv::Mat_<double>(3, 3) << s, 0.0, -s * c.x, 0.0, s, -s * c.y, 0.0, 0.0, 1.0);
}

std::vector<cv::Point2d> normalizePoints(const std::vector<cv::Point2d>& pts, const cv::Mat& T) {
    std::vector<cv::Point2d> out(pts.size());
    double t[3][3];
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) t[r][c] = T.at<double>(r, c);
    for (size_t i = 0; i < pts.size(); ++i) {
        double x = pts[i].x, y = pts[i].y;
        double den = t[2][0] * x + t[2][1] * y + t[2][2];
        out[i] = cv::Point2d((t[0][0] * x + t[0][1] * y + t[0][2]) / den,
                             (t[1][0] * x + t[1][1] * y + t[1][2]) / den);
    }
    return out;
}

// 自写单边 Jacobi SVD（one-sided Jacobi）：通过 Givens 旋转使 A 的各列两两正交，
// 列范数即奇异值，累积旋转矩阵 V 的第 j 列即对应右奇异向量，避免构造 A^T A 平方条件数。
double smallestRightSingularVector(const cv::Mat& A, cv::Mat& vecOut) {
    CV_Assert(A.rows >= A.cols && A.type() == CV_64F);
    const int m = A.rows, n = A.cols;
    cv::Mat B = A.clone();
    cv::Mat V = cv::Mat::eye(n, n, CV_64F);

    const int maxSweeps = 100;
    for (int sweep = 0; sweep < maxSweeps; ++sweep) {
        int rotations = 0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int r = 0; r < m; ++r) {
                    double bp = B.at<double>(r, p), bq = B.at<double>(r, q);
                    app += bp * bp;
                    aqq += bq * bq;
                    apq += bp * bq;
                }
                if (app < 1e-300 || aqq < 1e-300) continue;
                if (std::abs(apq) <= 1e-14 * std::sqrt(app * aqq)) continue;

                double c = 1.0, s = 0.0;
                if (app == aqq) {
                    c = std::sqrt(0.5);
                    s = -std::sqrt(0.5) * (apq > 0.0 ? 1.0 : -1.0);
                } else {
                    double zeta = (app - aqq) / (2.0 * apq);
                    double root = std::sqrt(zeta * zeta + 1.0);
                    // 方程 t^2 - 2*zeta*t - 1 = 0，利用两根之积为 -1 稳定求小根
                    double tLarge = (zeta > 0.0) ? (zeta + root) : (zeta - root);
                    double t = -1.0 / tLarge;
                    c = 1.0 / std::sqrt(1.0 + t * t);
                    s = t * c;
                }
                for (int r = 0; r < m; ++r) {
                    double bp = B.at<double>(r, p), bq = B.at<double>(r, q);
                    B.at<double>(r, p) = c * bp - s * bq;
                    B.at<double>(r, q) = s * bp + c * bq;
                }
                for (int r = 0; r < n; ++r) {
                    double vp = V.at<double>(r, p), vq = V.at<double>(r, q);
                    V.at<double>(r, p) = c * vp - s * vq;
                    V.at<double>(r, q) = s * vp + c * vq;
                }
                ++rotations;
            }
        }
        if (rotations == 0) break;
    }

    int minIdx = 0;
    double minSigma = 1e300;
    for (int j = 0; j < n; ++j) {
        double s2 = 0.0;
        for (int r = 0; r < m; ++r) {
            double v = B.at<double>(r, j);
            s2 += v * v;
        }
        double sj = std::sqrt(s2);
        if (sj < minSigma) { minSigma = sj; minIdx = j; }
    }
    vecOut = V.col(minIdx).clone();
    return minSigma;
}

void oneSidedJacobiSingularValues(const cv::Mat& A, std::vector<double>& svals) {
    CV_Assert(A.rows >= A.cols && A.type() == CV_64F);
    const int m = A.rows, n = A.cols;
    cv::Mat B = A.clone();
    for (int sweep = 0; sweep < 100; ++sweep) {
        int rotations = 0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int r = 0; r < m; ++r) {
                    double bp = B.at<double>(r, p), bq = B.at<double>(r, q);
                    app += bp * bp; aqq += bq * bq; apq += bp * bq;
                }
                if (app < 1e-300 || aqq < 1e-300) continue;
                if (std::abs(apq) <= 1e-14 * std::sqrt(app * aqq)) continue;
                double c = 1.0, s = 0.0;
                if (app == aqq) {
                    c = std::sqrt(0.5); s = -std::sqrt(0.5) * (apq > 0.0 ? 1.0 : -1.0);
                } else {
                    double zeta = (app - aqq) / (2.0 * apq);
                    double root = std::sqrt(zeta * zeta + 1.0);
                    double tLarge = (zeta > 0.0) ? (zeta + root) : (zeta - root);
                    double t = -1.0 / tLarge;
                    c = 1.0 / std::sqrt(1.0 + t * t);
                    s = t * c;
                }
                for (int r = 0; r < m; ++r) {
                    double bp = B.at<double>(r, p), bq = B.at<double>(r, q);
                    B.at<double>(r, p) = c * bp - s * bq;
                    B.at<double>(r, q) = s * bp + c * bq;
                }
                ++rotations;
            }
        }
        if (rotations == 0) break;
    }
    svals.assign(n, 0.0);
    for (int j = 0; j < n; ++j) {
        double s2 = 0.0;
        for (int r = 0; r < m; ++r) { double v = B.at<double>(r, j); s2 += v * v; }
        svals[j] = std::sqrt(s2);
    }
    std::sort(svals.begin(), svals.end(), std::greater<double>());
}

cv::Mat solveDLTNormalized(const std::vector<cv::Point2d>& src, const std::vector<cv::Point2d>& dst) {
    CV_Assert(src.size() == dst.size() && src.size() >= 4);
    cv::Mat Ts = computeNormalization(src);
    cv::Mat Td = computeNormalization(dst);
    auto sn = normalizePoints(src, Ts);
    auto dn = normalizePoints(dst, Td);
    cv::Mat Hn = solveDLTRawNormalized(sn, dn);
    // 反归一化还原到原始像素坐标系：H = Td^{-1} * Hn * Ts
    cv::Mat H = invert3x3(Td) * Hn * Ts;
    double s = std::abs(H.at<double>(2, 2)) > 1e-12 ? H.at<double>(2, 2) : cv::norm(H);
    return H / s;
}

// 在归一化坐标下用 Levenberg-Marquardt 最小化几何重投影误差（8 个自由参数，h22 固定为 1）
cv::Mat refineHomographyLM(const std::vector<cv::Point2d>& src,
                           const std::vector<cv::Point2d>& dst,
                           const cv::Mat& H0, int maxIters) {
    if (src.size() < 4) return H0;
    cv::Mat Ts = computeNormalization(src);
    cv::Mat Td = computeNormalization(dst);
    auto sn = normalizePoints(src, Ts);
    auto dn = normalizePoints(dst, Td);

    cv::Mat TdInv = invert3x3(Td);
    if (TdInv.empty()) return H0;
    cv::Mat Hn = TdInv * H0 * Ts;
    if (std::abs(Hn.at<double>(2, 2)) < 1e-12) return H0;
    Hn /= Hn.at<double>(2, 2);

    auto costOf = [&](const cv::Mat& Hm) {
        double c = 0.0;
        for (size_t i = 0; i < sn.size(); ++i) {
            double e = reprojectionErrorAt(Hm, sn[i], dn[i]);
            c += e * e;
        }
        return c;
    };

    double lambda = 1e-3;
    double cost = costOf(Hn);
    const int n = static_cast<int>(sn.size());

    for (int iter = 0; iter < maxIters; ++iter) {
        cv::Mat JtJ = cv::Mat::zeros(8, 8, CV_64F);
        cv::Mat Jtr = cv::Mat::zeros(8, 1, CV_64F);
        for (int i = 0; i < n; ++i) {
            double x = sn[i].x, y = sn[i].y;
            double den = Hn.at<double>(2, 0) * x + Hn.at<double>(2, 1) * y + 1.0;
            if (std::abs(den) < 1e-15) continue;
            double uHat = (Hn.at<double>(0, 0) * x + Hn.at<double>(0, 1) * y + Hn.at<double>(0, 2)) / den;
            double vHat = (Hn.at<double>(1, 0) * x + Hn.at<double>(1, 1) * y + Hn.at<double>(1, 2)) / den;
            double r[2] = {uHat - dn[i].x, vHat - dn[i].y};
            double J[2][8] = {
                {x / den, y / den, 1.0 / den, 0.0, 0.0, 0.0, -uHat * x / den, -uHat * y / den},
                {0.0, 0.0, 0.0, x / den, y / den, 1.0 / den, -vHat * x / den, -vHat * y / den}
            };
            for (int a = 0; a < 8; ++a) {
                for (int b = 0; b < 8; ++b) {
                    JtJ.at<double>(a, b) += J[0][a] * J[0][b] + J[1][a] * J[1][b];
                }
                Jtr.at<double>(a, 0) += J[0][a] * r[0] + J[1][a] * r[1];
            }
        }

        bool accepted = false;
        for (int inner = 0; inner < 12; ++inner) {
            cv::Mat A = JtJ.clone();
            for (int a = 0; a < 8; ++a) {
                A.at<double>(a, a) += lambda * std::max(JtJ.at<double>(a, a), 1e-12);
            }
            cv::Mat delta;
            if (!solveLinearGauss(A, -Jtr, delta)) { lambda *= 10.0; continue; }
            cv::Mat Htry = Hn.clone();
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    if (r == 2 && c == 2) continue;
                    int k = r * 3 + c;
                    Htry.at<double>(r, c) += delta.at<double>(k, 0);
                }
            }
            double newCost = costOf(Htry);
            if (newCost < cost) {
                double improvement = cost - newCost;
                Hn = Htry;
                cost = newCost;
                lambda = std::max(lambda * 0.3, 1e-12);
                accepted = true;
                if (improvement < 1e-14 || cv::norm(delta, cv::NORM_INF) < 1e-10) iter = maxIters;
                break;
            } else {
                lambda *= 5.0;
                if (lambda > 1e14) break;
            }
        }
        if (!accepted) break;
    }

    cv::Mat H = invert3x3(Td) * Hn * Ts;
    return H / H.at<double>(2, 2);
}

double meanReprojError(const std::vector<cv::Point2d>& src, const std::vector<cv::Point2d>& dst,
                       const cv::Mat& H, const std::vector<uchar>* mask) {
    auto errs = reprojErrors(src, dst, H, mask);
    if (errs.empty()) return 0.0;
    return std::accumulate(errs.begin(), errs.end(), 0.0) / static_cast<double>(errs.size());
}

double medianReprojError(const std::vector<cv::Point2d>& src, const std::vector<cv::Point2d>& dst,
                         const cv::Mat& H, const std::vector<uchar>* mask) {
    auto errs = reprojErrors(src, dst, H, mask);
    if (errs.empty()) return 0.0;
    std::sort(errs.begin(), errs.end());
    return errs[errs.size() / 2];
}

HomographyEstimate estimateDLTLeastSquares(const std::vector<cv::Point2d>& src,
                                           const std::vector<cv::Point2d>& dst, bool lmRefine) {
    HomographyEstimate res;
    if (src.size() < 4) return res;
    res.H = solveDLTNormalized(src, dst);
    if (lmRefine) res.H = refineHomographyLM(src, dst, res.H);
    res.inlierMask.assign(src.size(), 1);
    res.inliers = static_cast<int>(src.size());
    res.inlierRatio = 1.0;
    res.meanReprojErr = meanReprojError(src, dst, res.H);
    res.medianReprojErr = medianReprojError(src, dst, res.H);
    return res;
}

HomographyEstimate estimateFourPointDirect(const std::vector<cv::Point2d>& src,
                                           const std::vector<cv::Point2d>& dst) {
    HomographyEstimate res;
    if (src.size() < 4) return res;
    std::vector<cv::Point2d> s4(src.begin(), src.begin() + 4), d4(dst.begin(), dst.begin() + 4);
    res.H = solveDLTNormalized(s4, d4);
    res.inlierMask.assign(src.size(), 0);
    res.inliers = 4;
    res.inlierRatio = 4.0 / static_cast<double>(src.size());
    res.meanReprojErr = meanReprojError(src, dst, res.H);
    res.medianReprojErr = medianReprojError(src, dst, res.H);
    return res;
}

// 自实现 RANSAC：固定随机种子、最小四点抽样、共线退化剔除、距离阈值投票、
// 自适应提前终止 N = log(1-p) / log(1-w^4)，最后对全部内点做归一化 DLT（可选 LM）重估。
HomographyEstimate estimateRansacSelf(const std::vector<cv::Point2d>& src,
                                      const std::vector<cv::Point2d>& dst,
                                      double thresholdPx, int maxIters,
                                      double confidence, unsigned int seed,
                                      bool lmRefine, bool adaptiveStop) {
    HomographyEstimate best;
    const int n = static_cast<int>(src.size());
    if (n < 4) return best;

    std::mt19937 rng(seed);
    best.H = solveDLTNormalized(src, dst);
    best.inlierMask.assign(n, 0);

    int bestCount = -1;
    double bestErrSum = 1e300;
    cv::Mat bestModelH = best.H.clone();
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);

    auto sampleFour = [&](int outIdx[4]) {
        for (int k = 0; k < 4; ++k) {
            int j = k + static_cast<int>(rng() % static_cast<unsigned int>(n - k));
            std::swap(idx[k], idx[j]);
            outIdx[k] = idx[k];
        }
    };

    int iters = 0;
    int limit = std::max(1, maxIters);
    while (iters < limit) {
        ++iters;
        int s[4];
        sampleFour(s);
        std::vector<cv::Point2d> s4(4), d4(4);
        for (int k = 0; k < 4; ++k) { s4[k] = src[s[k]]; d4[k] = dst[s[k]]; }
        if (isDegenerateSample(s4, d4)) continue;

        cv::Mat Hcand = solveDLTNormalized(s4, d4);
        double denCheck = Hcand.at<double>(2, 2);
        if (!std::isfinite(denCheck) || std::abs(denCheck) < 1e-12) continue;

        std::vector<uchar> mask(n, 0);
        int cnt = 0;
        double errSum = 0.0;
        for (int i = 0; i < n; ++i) {
            double e = reprojectionErrorAt(Hcand, src[i], dst[i]);
            if (e < thresholdPx) { mask[i] = 1; ++cnt; errSum += e; }
        }

        if (cnt > bestCount || (cnt == bestCount && errSum < bestErrSum)) {
            bestCount = cnt;
            bestErrSum = errSum;
            best.inlierMask = mask;
            bestModelH = Hcand;
        }

        if (adaptiveStop && bestCount >= 4) {
            double w = static_cast<double>(bestCount) / static_cast<double>(n);
            double w4 = w * w * w * w;
            if (w4 >= 0.999999999) { limit = std::min(iters, limit); break; }
            double denom = std::log(std::max(1e-12, 1.0 - w4));
            double needed = std::log(1.0 - confidence) / denom;
            if (needed < static_cast<double>(limit)) limit = static_cast<int>(std::ceil(needed));
        }
    }

    best.iterationsRun = iters;
    std::vector<cv::Point2d> inSrc, inDst;
    for (int i = 0; i < n; ++i) {
        if (best.inlierMask[i]) { inSrc.push_back(src[i]); inDst.push_back(dst[i]); }
    }
    best.H = bestModelH;
    if (inSrc.size() >= 4) {
        cv::Mat Href = solveDLTNormalized(inSrc, inDst);
        cv::Mat invCheck = invert3x3(Href);
        if (!Href.empty() && !invCheck.empty() && cv::checkRange(Href, true)) {
            best.H = Href;
            if (lmRefine) {
                cv::Mat Hlm = refineHomographyLM(inSrc, inDst, best.H);
                if (!Hlm.empty() && !invert3x3(Hlm).empty() && cv::checkRange(Hlm, true)) best.H = Hlm;
            }
        }
    }
    // 重估后按阈值重新确认一次内点掩码（标准 RANSAC 收尾），再计算指标
    std::vector<uchar> finalMask(n, 0);
    int finalCnt = 0;
    for (int i = 0; i < n; ++i) {
        if (reprojectionErrorAt(best.H, src[i], dst[i]) < thresholdPx) { finalMask[i] = 1; ++finalCnt; }
    }
    best.inlierMask = finalMask;
    best.inliers = finalCnt;
    best.inlierRatio = static_cast<double>(finalCnt) / static_cast<double>(n);
    best.meanReprojErr = meanReprojError(src, dst, best.H, &best.inlierMask);
    best.medianReprojErr = medianReprojError(src, dst, best.H, &best.inlierMask);
    cv::Mat invFinal = invert3x3(best.H);
    best.degenerate = (invFinal.empty() || best.inliers < 6 || best.meanReprojErr > thresholdPx);
    return best;
}

std::vector<cv::Point2d> imageCorners(int w, int h) {
    return {{0.0, 0.0}, {static_cast<double>(w), 0.0},
            {static_cast<double>(w), static_cast<double>(h)}, {0.0, static_cast<double>(h)}};
}

double polygonArea(const std::vector<cv::Point2d>& poly) {
    double s = 0.0;
    int n = static_cast<int>(poly.size());
    for (int i = 0; i < n; ++i) {
        const auto& a = poly[i];
        const auto& b = poly[(i + 1) % n];
        s += a.x * b.y - b.x * a.y;
    }
    return std::abs(s) * 0.5;
}

std::vector<cv::Point2d> intersectConvexPolygons(const std::vector<cv::Point2d>& subject,
                                                 const std::vector<cv::Point2d>& clipPoly) {
    if (subject.empty() || clipPoly.size() < 3) return {};
    double signedA = 0.0;
    int m = static_cast<int>(clipPoly.size());
    for (int i = 0; i < m; ++i) {
        signedA += clipPoly[i].x * clipPoly[(i + 1) % m].y - clipPoly[(i + 1) % m].x * clipPoly[i].y;
    }
    double orient = signedA >= 0.0 ? 1.0 : -1.0;

    std::vector<cv::Point2d> out = subject;
    for (int i = 0; i < m && !out.empty(); ++i) {
        cv::Point2d a = clipPoly[i], b = clipPoly[(i + 1) % m];
        std::vector<cv::Point2d> input = out;
        out.clear();
        auto cross2 = [&](const cv::Point2d& p) {
            return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        };
        for (size_t k = 0; k < input.size(); ++k) {
            cv::Point2d cur = input[k];
            cv::Point2d prev = input[(k + input.size() - 1) % input.size()];
            double dc = cross2(cur) * orient;
            double dp = cross2(prev) * orient;
            if (dc >= -1e-9) {
                if (dp < -1e-9) {
                    double t = (dp) / (dp - dc);
                    out.push_back(prev + (cur - prev) * t);
                }
                out.push_back(cur);
            } else if (dp >= -1e-9) {
                double t = (dp) / (dp - dc);
                out.push_back(prev + (cur - prev) * t);
            }
        }
    }
    return out;
}

bool isQuadSelfIntersectingOrFlipped(const std::vector<cv::Point2d>& quad, double referenceArea) {
    if (quad.size() != 4) return true;
    for (const auto& p : quad) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return true;
        if (std::abs(p.x) > 1e6 || std::abs(p.y) > 1e6) return true;
    }
    double a = polygonArea(quad);
    if (referenceArea > 1.0 && (a < 0.05 * referenceArea || a > 50.0 * referenceArea)) return true;
    return false;
}

}  // namespace stitch
