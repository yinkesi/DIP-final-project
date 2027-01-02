#include "canny.h"
#include <cmath>
#include <queue>

namespace edge {
Image gaussianSmooth(const Image& src, int k, double sigma) {
    Kernel g = gaussianKernel(k, sigma);
    return separableConvolution(src, g, g, cv::BORDER_REPLICATE);
}

Gradient sobelGradient(const Image& smooth) {
    // 第一题的卷积会翻转核，因此实际差分为右减左、下减上。
    const Kernel s{1, 2, 1}, d{1, 0, -1};
    Image gx = separableConvolution(smooth, s, d, cv::BORDER_REPLICATE);
    Image gy = separableConvolution(smooth, d, s, cv::BORDER_REPLICATE);
    Gradient grad{Image(smooth.size()), Image(smooth.size())};
    for (int y = 0; y < smooth.rows; ++y) {
        for (int x = 0; x < smooth.cols; ++x) {
            double dx = gx(y,x), dy = gy(y,x);
            grad.magnitude(y,x) = std::sqrt(dx*dx + dy*dy);
            grad.angle(y,x) = std::atan2(dy, dx);
        }
    }
    return grad;
}

Image nonMaxSuppression(const Gradient& grad, bool interpolate) {
    const Image& m = grad.magnitude;
    Image out(m.size(), 0.0);
    // 外圈缺少完整邻域，保留为零。图像坐标的 y 轴向下。
    for (int y = 1; y < m.rows - 1; ++y) {
        for (int x = 1; x < m.cols - 1; ++x) {
            if (m(y,x) == 0) continue;
            double a = grad.angle(y,x);
            if (a < 0) a += CV_PI;
            if (a >= CV_PI) a -= CV_PI;
            double forward, backward;
            if (!interpolate) {
                int dir = int((a + CV_PI/8) / (CV_PI/4)) % 4;
                const int dx[] = {1, 1, 0, -1}, dy[] = {0, 1, 1, 1};
                forward = m(y + dy[dir], x + dx[dir]);
                backward = m(y - dy[dir], x - dx[dir]);
            } else {
                // 梯度直线与相邻行或列相交，在交点两侧像素之间线性插值。
                double u = std::cos(a), v = std::sin(a);
                int sx = u < 0 ? -1 : 1;
                bool horizontal = std::abs(u) >= v;
                double t = horizontal ? v / std::abs(u) : std::abs(u) / v;
                auto sample = [&](int sign) {
                    // sign*sx 保证横向插值时目标点恒落在 x 与 xx 之间，权重 t 始终在 [0,1]。
                    int xx = x + sign*sx, yy = y + sign;
                    double axis = horizontal ? m(y,xx) : m(yy,x);
                    return axis + t * (m(yy,xx) - axis);
                };
                forward = sample(1);
                backward = sample(-1);
            }
            // 一侧严格大于，避免同高的两个相邻峰都留下。
            if (m(y,x) > backward && m(y,x) >= forward) out(y,x) = m(y,x);
        }
    }
    return out;
}

cv::Mat1b doubleThreshold(const Image& nms, double low, double high) {
    CV_Assert(high > low && low >= 0);
    cv::Mat1b labels(nms.size(), uchar(0));
    for (int y = 0; y < nms.rows; ++y) {
        for (int x = 0; x < nms.cols; ++x) {
            double value = nms(y,x);
            if (value >= high) labels(y,x) = Strong;
            else if (value > 0 && value >= low) labels(y,x) = Weak;
        }
    }
    return labels;
}

cv::Mat1b hysteresisBFS(const cv::Mat1b& labels) {
    cv::Mat1b edges(labels.size(), uchar(0));
    std::queue<cv::Point> q;
    for (int y = 0; y < labels.rows; ++y) {
        for (int x = 0; x < labels.cols; ++x) {
            if (labels(y,x) == Strong) {
                edges(y,x) = Strong;
                q.emplace(x,y);
            }
        }
    }
    while (!q.empty()) {
        cv::Point p = q.front();
        q.pop();
        for (int y = p.y-1; y <= p.y+1; ++y) {
            for (int x = p.x-1; x <= p.x+1; ++x) {
                if (y < 0 || y >= labels.rows || x < 0 || x >= labels.cols) continue;
                if (labels(y,x) != Weak || edges(y,x)) continue;
                edges(y,x) = Strong;  // 入队即标记，避免多个邻居重复入队。
                q.emplace(x,y);
            }
        }
    }
    return edges;
}

Result detect(const Gradient& grad, double low, double high, bool interpolate) {
    Result result;
    result.nms = nonMaxSuppression(grad, interpolate);
    result.labels = doubleThreshold(result.nms, low, high);
    result.edges = hysteresisBFS(result.labels);
    return result;
}
}
