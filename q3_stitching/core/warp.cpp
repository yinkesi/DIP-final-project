#include <opencv2/imgproc.hpp>
#include "warp.h"

#include <algorithm>
#include <cmath>
#include "homography.h"

namespace stitch {

// 自实现逆向映射 + 双线性插值透视变换（不调用 OpenCV warpPerspective）。
// 先求复合矩阵 M = T * G 的逆矩阵 Minv，将画布整数坐标 (X, Y) 映回源图连续坐标 (x, y)，
// 取周围四个整数像素 (x0,y0)...(x0+1,y0+1) 按距离权重做双线性加权。
void warpBilinearSelf(const cv::Mat& src, const cv::Mat& M, int canvasW, int canvasH,
                      cv::Mat& outImg, cv::Mat& outMask) {
    CV_Assert(src.type() == CV_8UC3);
    outImg = cv::Mat(canvasH, canvasW, CV_8UC3, cv::Scalar(0, 0, 0));
    outMask = cv::Mat(canvasH, canvasW, CV_8UC1, cv::Scalar(0));
    cv::Mat Minv = invert3x3(M);
    if (Minv.empty() || !cv::checkRange(Minv, true)) return;
    double mi[3][3]; for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) mi[r][c] = Minv.at<double>(r, c);
    const int sw = src.cols, sh = src.rows;
    if (sw < 2 || sh < 2) return;

        for (int Y = 0; Y < canvasH; ++Y) {
            uchar* mrow = outMask.ptr<uchar>(Y);
        cv::Vec3b* irow = outImg.ptr<cv::Vec3b>(Y);
        for (int X = 0; X < canvasW; ++X) {
            double den = mi[2][0] * X + mi[2][1] * Y + mi[2][2];
            if (std::abs(den) < 1e-12) continue;
            double x = (mi[0][0] * X + mi[0][1] * Y + mi[0][2]) / den;
            double y = (mi[1][0] * X + mi[1][1] * Y + mi[1][2]) / den;
            // 先在浮点域严格限定范围，避免大坐标强转 int 溢出导致越界
            if (!std::isfinite(x) || !std::isfinite(y)) continue;
            if (x < 0.0 || y < 0.0 || x >= static_cast<double>(sw - 1) || y >= static_cast<double>(sh - 1)) continue;

            int x0 = static_cast<int>(std::floor(x));
            int y0 = static_cast<int>(std::floor(y));

            double dx = x - x0;
            double dy = y - y0;
            double w00 = (1.0 - dx) * (1.0 - dy);
            double w10 = dx * (1.0 - dy);
            double w01 = (1.0 - dx) * dy;
            double w11 = dx * dy;

            const cv::Vec3b& p00 = src.at<cv::Vec3b>(y0, x0);
            const cv::Vec3b& p10 = src.at<cv::Vec3b>(y0, x0 + 1);
            const cv::Vec3b& p01 = src.at<cv::Vec3b>(y0 + 1, x0);
            const cv::Vec3b& p11 = src.at<cv::Vec3b>(y0 + 1, x0 + 1);

            for (int c = 0; c < 3; ++c) {
                double v = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
                irow[X][c] = cv::saturate_cast<uchar>(v);
            }
            mrow[X] = 255;
        }
    }
}

cv::Mat makeTranslation(double tx, double ty) {
    return (cv::Mat_<double>(3, 3) << 1.0, 0.0, tx, 0.0, 1.0, ty, 0.0, 0.0, 1.0);
}

// 投影全部图像的四角到基准坐标系，求最小包围盒与平移补偿矩阵 T（向下取整左上，向上取整右下）
void computeCanvasTransform(const std::vector<cv::Mat>& globalH,
                            const std::vector<cv::Size>& sizes,
                            int& outW, int& outH, cv::Mat& outT,
                            std::vector<std::vector<cv::Point2d>>& warpedQuads) {
    warpedQuads.clear();
    double minX = 1e300, minY = 1e300, maxX = -1e300, maxY = -1e300;
    for (size_t i = 0; i < globalH.size(); ++i) {
        auto c = imageCorners(sizes[i].width, sizes[i].height);
        auto q = applyHomography(globalH[i], c);
        for (const auto& p : q) {
            minX = std::min(minX, p.x); minY = std::min(minY, p.y);
            maxX = std::max(maxX, p.x); maxY = std::max(maxY, p.y);
        }
        warpedQuads.push_back(q);
    }
    double tx = -std::floor(minX);
    double ty = -std::floor(minY);
    outT = makeTranslation(tx, ty);
    outW = static_cast<int>(std::ceil(maxX) + tx);
    outH = static_cast<int>(std::ceil(maxY) + ty);
    // 将 warpedQuads 转换到补偿后的全景画布坐标系，方便直接绘制
    for (auto& quad : warpedQuads) {
        for (auto& p : quad) { p.x += tx; p.y += ty; }
    }
}

void compositeOverwrite(const std::vector<cv::Mat>& warpedImgs,
                        const std::vector<cv::Mat>& warpedMasks,
                        cv::Mat& outCanvas, cv::Mat& outDrawCount) {
    const int H = warpedImgs[0].rows, W = warpedImgs[0].cols;
    outCanvas = cv::Mat(H, W, CV_8UC3, cv::Scalar(0, 0, 0));
    // 最多五张图，每像素计数 0..5。下游按单字节有效掩码读取。
    CV_Assert(warpedImgs.size() <= 255 && warpedMasks.size() == warpedImgs.size());
    outDrawCount = cv::Mat(H, W, CV_8UC1, cv::Scalar(0));
    // 按给定顺序依次把有效像素覆盖绘制到画布上（直接覆盖拼接）
    for (size_t k = 0; k < warpedImgs.size(); ++k) {
        const cv::Mat& img = warpedImgs[k];
        const cv::Mat& msk = warpedMasks[k];
        for (int y = 0; y < H; ++y) {
            const uchar* mr = msk.ptr<uchar>(y);
            const cv::Vec3b* ir = img.ptr<cv::Vec3b>(y);
            cv::Vec3b* dr = outCanvas.ptr<cv::Vec3b>(y);
            uchar* cr = outDrawCount.ptr<uchar>(y);
            for (int x = 0; x < W; ++x) {
                if (mr[x]) {
                    dr[x] = ir[x];
                    cr[x] += 1;
                }
            }
        }
    }
}

// 自实现重叠区距离权重羽化平滑融合（附加对照组，非必做要求）：
// 每幅图在其源坐标系中的横向边缘距离权重 w(x) = min(x, W-1-x)/(0.5*W) 截断到 [0,1]，
// 画布重叠区各图按权重归一化加权平均，消除硬覆盖台阶。
void compositeFeather(const std::vector<cv::Mat>& srcImgs,
                      const std::vector<cv::Mat>& globalH,
                      const std::vector<cv::Size>& srcSizes,
                      int canvasW, int canvasH, const cv::Mat& T,
                      cv::Mat& outCanvas) {
    outCanvas = cv::Mat(canvasH, canvasW, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat sumW(canvasH, canvasW, CV_64F, cv::Scalar(0));
    cv::Mat accBgr(canvasH, canvasW, CV_64FC3, cv::Scalar(0, 0, 0));

    for (size_t k = 0; k < srcImgs.size(); ++k) {
        cv::Mat M = T * globalH[k];
        cv::Mat Minv = invert3x3(M);
        if (Minv.empty() || !cv::checkRange(Minv, true)) continue;
        double mi[3][3]; for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) mi[r][c] = Minv.at<double>(r, c);
        const int sw = srcSizes[k].width, sh = srcSizes[k].height;
        if (sw < 2 || sh < 2) continue;
        const cv::Mat& src = srcImgs[k];

        for (int Y = 0; Y < canvasH; ++Y) {
            double* swr = sumW.ptr<double>(Y);
            cv::Vec3d* ar = accBgr.ptr<cv::Vec3d>(Y);
            for (int X = 0; X < canvasW; ++X) {
                double den = mi[2][0] * X + mi[2][1] * Y + mi[2][2];
                if (std::abs(den) < 1e-12) continue;
                double x = (mi[0][0] * X + mi[0][1] * Y + mi[0][2]) / den;
                double y = (mi[1][0] * X + mi[1][1] * Y + mi[1][2]) / den;
                if (!std::isfinite(x) || !std::isfinite(y)) continue;
                if (x < 0.0 || y < 0.0 || x >= static_cast<double>(sw - 1) || y >= static_cast<double>(sh - 1)) continue;
                int x0 = static_cast<int>(std::floor(x));
                int y0 = static_cast<int>(std::floor(y));

                double halfW = 0.5 * sw;
                double wx = std::min(static_cast<double>(x0), sw - 1.0 - x0) / halfW;
                wx = std::min(1.0, std::max(0.0, wx));
                // 额外加入极小平底权重的平滑过渡：纯线性距离权重即可
                double w = wx + 1e-3;

                double dx = x - x0, dy = y - y0;
                double w00 = (1.0 - dx) * (1.0 - dy), w10 = dx * (1.0 - dy);
                double w01 = (1.0 - dx) * dy, w11 = dx * dy;
                const cv::Vec3b& p00 = src.at<cv::Vec3b>(y0, x0);
                const cv::Vec3b& p10 = src.at<cv::Vec3b>(y0, x0 + 1);
                const cv::Vec3b& p01 = src.at<cv::Vec3b>(y0 + 1, x0);
                const cv::Vec3b& p11 = src.at<cv::Vec3b>(y0 + 1, x0 + 1);

                swr[X] += w;
                for (int c = 0; c < 3; ++c) {
                    double val = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
                    ar[X][c] += w * val;
                }
            }
        }
    }

    for (int y = 0; y < canvasH; ++y) {
        const double* swr = sumW.ptr<double>(y);
        const cv::Vec3d* ar = accBgr.ptr<cv::Vec3d>(y);
        cv::Vec3b* dr = outCanvas.ptr<cv::Vec3b>(y);
        for (int x = 0; x < canvasW; ++x) {
            if (swr[x] > 1e-12) {
                dr[x][0] = cv::saturate_cast<uchar>(ar[x][0] / swr[x]);
                dr[x][1] = cv::saturate_cast<uchar>(ar[x][1] / swr[x]);
                dr[x][2] = cv::saturate_cast<uchar>(ar[x][2] / swr[x]);
            }
        }
    }
}

double overlapMeanAbsDiffGray(const cv::Mat& warpedA, const cv::Mat& maskA,
                              const cv::Mat& warpedB, const cv::Mat& maskB) {
    double sum = 0.0;
    long long cnt = 0;
    for (int y = 0; y < warpedA.rows; ++y) {
        const uchar* ma = maskA.ptr<uchar>(y);
        const uchar* mb = maskB.ptr<uchar>(y);
        const cv::Vec3b* a = warpedA.ptr<cv::Vec3b>(y);
        const cv::Vec3b* b = warpedB.ptr<cv::Vec3b>(y);
        for (int x = 0; x < warpedA.cols; ++x) {
            if (ma[x] && mb[x]) {
                double ga = 0.299 * a[x][2] + 0.587 * a[x][1] + 0.114 * a[x][0];
                double gb = 0.299 * b[x][2] + 0.587 * b[x][1] + 0.114 * b[x][0];
                sum += std::abs(ga - gb);
                ++cnt;
            }
        }
    }
    return cnt > 0 ? sum / static_cast<double>(cnt) : 0.0;
}

std::vector<double> horizontalScanlineGray(const cv::Mat& bgr, int y, int x0, int x1) {
    std::vector<double> out;
    x0 = std::max(0, x0);
    x1 = std::min(bgr.cols - 1, x1);
    y = std::max(0, std::min(bgr.rows - 1, y));
    const cv::Vec3b* row = bgr.ptr<cv::Vec3b>(y);
    for (int x = x0; x <= x1; ++x) {
        out.push_back(0.299 * row[x][2] + 0.587 * row[x][1] + 0.114 * row[x][0]);
    }
    return out;
}


// 对水平序列做逐对合成。逐行寻找颜色差小、转折少的接缝，只在缝边混合。
cv::Mat seamComposite(const std::vector<cv::Mat>& images, const std::vector<cv::Mat>& masks) {
    CV_Assert(images.size() == masks.size() && !images.empty());
    cv::Mat dst = images.front().clone(), used = masks.front().clone();
    int w = dst.cols, h = dst.rows;
    for (size_t i = 1; i < images.size(); ++i) {
        const auto& next = images[i];
        cv::Mat both;
        cv::bitwise_and(used, masks[i], both);
        cv::Rect box = cv::boundingRect(both);
        cv::Mat1i parent(box.height, box.width, -1);
        std::vector<double> prev(box.width, 0), cur(box.width);
        std::vector<int> seam(h, -1);
        int last = -1;
        for (int y = 0; y < box.height; ++y) {
            int row = y + box.y;
            double best = 1e20;
            int end = -1;
            for (int x = 0; x < box.width; ++x) {
                int col = x + box.x;
                cur[x] = 1e20;
                if (!both.at<uchar>(row,col)) continue;
                double cost = 1e20;
                for (int k = std::max(0, x-4); k <= std::min(box.width-1,x+4); ++k) {
                    double v = prev[k] + 1.8 * std::abs(x-k);
                    if (v < cost) { cost = v; parent(y,x) = k; }
                }
                if (cost >= 1e19) {
                    if (last < 0) cost = 0;
                    else { cost = prev[last] + 1.8 * std::abs(x-last); parent(y,x) = last; }
                }
                const auto a = dst.at<cv::Vec3b>(row,col), b = next.at<cv::Vec3b>(row,col);
                double diff = 0;
                for (int c=0; c<3; ++c) diff += std::abs(int(a[c])-b[c])/3.0;
                cur[x] = cost + diff + 2*std::abs(double(x)/box.width-0.5);
                if (cur[x] < best) { best = cur[x]; end = x; }
            }
            last = end;
            prev.swap(cur);
        }
        for (int y=box.height-1; y>=0 && last>=0; --y) {
            seam[y+box.y] = last + box.x;
            last = parent(y,last);
        }
        for (int y=0; y<h; ++y) {
            auto a = dst.ptr<cv::Vec3b>(y);
            auto b = next.ptr<cv::Vec3b>(y);
            for (int x=0; x<w; ++x) {
                if (!masks[i].at<uchar>(y,x)) continue;
                if (!used.at<uchar>(y,x) || seam[y]<0 || x>=seam[y]+8) a[x]=b[x];
                else if (x>seam[y]-8) {
                    double t = (x-seam[y]+8)/16.0;
                    for (int c=0;c<3;++c) a[x][c]=cv::saturate_cast<uchar>((1-t)*a[x][c]+t*b[x][c]);
                }
            }
        }
        cv::bitwise_or(used, masks[i], used);
    }
    return dst;
}

}  // namespace stitch
