#include "operators.h"
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace edge {
cv::Mat1b binaryAbove(const Image& mag, double threshold) {
    cv::Mat1b out(mag.size(), uchar(0));
    for (int y = 0; y < mag.rows; ++y) {
        for (int x = 0; x < mag.cols; ++x) {
            if (mag(y,x) >= threshold) out(y,x) = 255;
        }
    }
    return out;
}

Image laplacianOfGaussian(const Image& src, int k, double sigma) {
    CV_Assert(k >= 3 && k % 2 == 1 && sigma > 0);
    // 高斯拉普拉斯算子：中心为正、外圈为负的“墨西哥帽”形状。
    Image kernel(k, k, 0.0);
    double sum = 0;
    for (int y = 0; y < k; ++y) {
        for (int x = 0; x < k; ++x) {
            double dx = x - k/2, dy = y - k/2;
            double r2 = dx*dx + dy*dy;
            kernel(y,x) = (2.0 - r2/(sigma*sigma)) * std::exp(-r2/(2*sigma*sigma))
                          / (2*CV_PI*std::pow(sigma, 4));
            sum += kernel(y,x);
        }
    }
    // 离散采样后权重和未必恰好为 0，减去均值保证平坦灰度区响应严格为 0，不产生假零点。
    double mean = sum / (k*k);
    for (int y = 0; y < k; ++y)
        for (int x = 0; x < k; ++x) kernel(y,x) -= mean;

    // convolution2D 内部翻转核，但 LoG 关于中心对称，翻转后不变。
    return convolution2D(src, kernel, cv::BORDER_REPLICATE);
}

cv::Mat1b zeroCrossing(const Image& logImg, double minDiff,
                      const Image& gradMag, double gateThreshold) {
    CV_Assert(gradMag.size() == logImg.size());
    cv::Mat1b out(logImg.size(), uchar(0));
    // 四个无向方向正好覆盖八邻域里的每一对相邻像素各一次，避免正反对称重复标记。
    const int dy[4] = {0, 1, 1, 1}, dx[4] = {1, 0, 1, -1};
    for (int y = 1; y < logImg.rows - 1; ++y) {
        for (int x = 1; x < logImg.cols - 1; ++x) {
            double v = logImg(y,x);
            if (v == 0) continue;
            bool hit = false;
            for (int k = 0; k < 4 && !hit; ++k) {
                int yy = y + dy[k], xx = x + dx[k];
                double n = logImg(yy,xx);
                // 严格异号（跨过 0）且变化坡度够大，排除浮点微抖动。
                if (v*n < 0 && std::abs(v - n) >= minDiff) {
                    if (gateThreshold <= 0 ||
                        std::max(gradMag(y,x), gradMag(yy,xx)) >= gateThreshold)
                        hit = true;
                }
            }
            if (hit) out(y,x) = 255;
        }
    }
    return out;
}

cv::Mat1b officialCanny(const cv::Mat1b& src8, double low, double high, bool l2gradient) {
    cv::Mat1b out;
    cv::Canny(src8, out, low, high, 3, l2gradient);
    return out;
}

Metrics compareEdges(const cv::Mat1b& edges, const cv::Mat1b& ref, int fragmentMax) {
    CV_Assert(edges.size() == ref.size());
    long long tp = 0, fp = 0, fn = 0;
    for (int y = 0; y < edges.rows; ++y) {
        const uchar* e = edges[y];
        const uchar* r = ref[y];
        for (int x = 0; x < edges.cols; ++x) {
            if (e[x]) {
                if (r[x]) ++tp; else ++fp;
            } else if (r[x]) {
                ++fn;
            }
        }
    }
    Metrics m;
    m.edgePixels = int(tp + fp);
    m.fpPixels = int(fp);
    m.fnPixels = int(fn);
    m.edgeRatio = double(m.edgePixels) / double(edges.total());
    m.iou = (tp + fp + fn) > 0 ? double(tp) / double(tp + fp + fn) : 0.0;
    m.precision = (tp + fp) > 0 ? double(tp) / double(tp + fp) : 0.0;
    m.recall = (tp + fn) > 0 ? double(tp) / double(tp + fn) : 0.0;

    // 1 像素容差：把对方结果用 3x3 核膨胀一次，统计偏差像素是否只是落在对方边缘紧邻位置。
    cv::Mat1b refDil, selfDil;
    cv::dilate(ref, refDil, cv::getStructuringElement(cv::MORPH_RECT, {3,3}));
    cv::dilate(edges, selfDil, cv::getStructuringElement(cv::MORPH_RECT, {3,3}));
    long long fpNear = 0, fnNear = 0;
    for (int y = 0; y < edges.rows; ++y) {
        for (int x = 0; x < edges.cols; ++x) {
            if (edges(y,x) && !ref(y,x) && refDil(y,x)) ++fpNear;
            if (!edges(y,x) && ref(y,x) && selfDil(y,x)) ++fnNear;
        }
    }
    m.precision1px = (tp + fp) > 0 ? double(tp + fpNear) / double(tp + fp) : 0.0;
    m.recall1px = (tp + fn) > 0 ? double(tp + fnNear) / double(tp + fn) : 0.0;

    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(edges, labels, stats, centroids, 8, CV_32S);
    for (int i = 1; i < n; ++i) {  // 0 号是背景标签，必须从 1 开始统计
        if (stats.at<int>(i, cv::CC_STAT_AREA) <= fragmentMax) ++m.smallFragments;
    }
    return m;
}
}

namespace edge {
OffsetStats measureOffset(const cv::Mat1b& detected, const cv::Mat1b& ref, double maxMatchPx) {
    CV_Assert(detected.size() == ref.size());
    cv::Mat1b inverted;
    cv::Mat dist;  // 距离变换输出浮点图，不能用固定类型的 Mat1b 接收
    cv::bitwise_not(detected, inverted);  // 检出边缘为 0，其余为 255
    // distanceTransform 计算每个非零像素到最近零像素（即最近检出边缘）的精确欧氏距离
    cv::distanceTransform(inverted, dist, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    double sum = 0;
    int matched = 0, within2 = 0, totalRef = 0;
    for (int y = 0; y < ref.rows; ++y) {
        for (int x = 0; x < ref.cols; ++x) {
            if (!ref(y,x)) continue;
            ++totalRef;
            float d = dist.at<float>(y,x);
            if (d <= 2.0f) ++within2;
            if (d <= maxMatchPx) {
                sum += d;
                ++matched;
            }
        }
    }
    OffsetStats s;
    s.meanOffsetPx = matched > 0 ? sum / matched : maxMatchPx;
    s.within2pxRatio = totalRef > 0 ? double(within2) / totalRef : 0.0;
    return s;
}
}
