#include "plot_q3.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <direct.h>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace stitch {
namespace {

const cv::Scalar C_BLUE(205, 95, 35);
const cv::Scalar C_RED(40, 40, 210);
const cv::Scalar C_ORANGE(30, 140, 230);
const cv::Scalar C_GREEN(50, 190, 50);
const cv::Scalar C_YELLOW(30, 225, 235);
const cv::Scalar C_PURPLE(195, 80, 165);
const cv::Scalar C_CYAN(225, 200, 45);
const cv::Scalar C_GRAY(135, 135, 135);
const cv::Scalar C_DARK(40, 40, 40);
const cv::Scalar C_BG(248, 248, 248);

void ensureDir(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        char ch = path[i];
        if (ch == '\\') ch = '/';
        cur.push_back(ch);
        if (ch == '/' || i + 1 == path.size()) {
            std::string dir = cur;
            while (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
            if (!dir.empty()) _mkdir(dir.c_str());
        }
    }
}

void ensureParent(const std::string& filePath) {
    size_t pos = filePath.find_last_of("/\\");
    if (pos != std::string::npos) ensureDir(filePath.substr(0, pos));
}

std::string fmt2(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f", v);
    return std::string(buf);
}

std::string fmt1(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f", v);
    return std::string(buf);
}

void putTextLeft(cv::Mat& img, const std::string& text, cv::Point org, double scale = 0.58,
                 cv::Scalar color = C_DARK, int thickness = 1) {
    int width = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, nullptr).width;
    if (width > 0 && org.x >= 0 && org.x < img.cols - 8) scale *= std::min(1.0, (img.cols-org.x-8.0)/width);
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv::LINE_AA);
}

cv::Mat makeBanner(int width, int height, const std::string& l1, const std::string& l2 = "") {
    cv::Mat b(height, width, CV_8UC3, C_BG);
    if (!l2.empty()) {
        putTextLeft(b, l1, cv::Point(12, 25), 0.62, C_DARK, 1);
        putTextLeft(b, l2, cv::Point(12, 50), 0.52, cv::Scalar(80, 80, 80), 1);
    } else {
        putTextLeft(b, l1, cv::Point(12, height / 2 + 6), 0.65, C_DARK, 2);
    }
    return b;
}

cv::Mat fitToHeight(const cv::Mat& src, int h) {
    double s = static_cast<double>(h) / src.rows;
    cv::Mat dst;
    cv::resize(src, dst, cv::Size(static_cast<int>(std::lround(src.cols * s)), h), 0.0, 0.0, cv::INTER_AREA);
    return dst;
}

cv::Mat hconcatWithGap(const std::vector<cv::Mat>& imgs, int gap, cv::Scalar bg = C_BG) {
    int totalW = 0, maxH = 0;
    for (const auto& im : imgs) { totalW += im.cols; maxH = std::max(maxH, im.rows); }
    totalW += gap * static_cast<int>(imgs.size() + 1);
    cv::Mat canvas(maxH + 2 * gap, totalW, CV_8UC3, bg);
    int x = gap;
    for (const auto& im : imgs) {
        im.copyTo(canvas(cv::Rect(x, gap, im.cols, im.rows)));
        x += im.cols + gap;
    }
    return canvas;
}

cv::Mat vconcatWithGap(const std::vector<cv::Mat>& imgs, int gap, cv::Scalar bg = C_BG) {
    int maxW = 0, totalH = 0;
    for (const auto& im : imgs) { maxW = std::max(maxW, im.cols); totalH += im.rows; }
    totalH += gap * static_cast<int>(imgs.size() + 1);
    cv::Mat canvas(totalH, maxW + 2 * gap, CV_8UC3, bg);
    int y = gap;
    for (const auto& im : imgs) {
        int x = gap + (maxW - im.cols) / 2;
        im.copyTo(canvas(cv::Rect(x, y, im.cols, im.rows)));
        y += im.rows + gap;
    }
    return canvas;
}

void drawRichKeypoints(cv::Mat& canvas, const std::vector<cv::KeyPoint>& kps) {
    for (const auto& kp : kps) {
        cv::Point c(cvRound(kp.pt.x), cvRound(kp.pt.y));
        int r = std::max(3, cvRound(kp.size * 0.35));
        cv::circle(canvas, c, r, C_GREEN, 1, cv::LINE_AA);
        double a = kp.angle * CV_PI / 180.0;
        cv::Point tip(cvRound(kp.pt.x + r * std::cos(a)), cvRound(kp.pt.y + r * std::sin(a)));
        cv::line(canvas, c, tip, C_ORANGE, 1, cv::LINE_AA);
        cv::circle(canvas, c, 1, C_BLUE, -1, cv::LINE_AA);
    }
}

cv::Mat keypointLegendBar(int width, size_t count) {
    cv::Mat b(34, width, CV_8UC3, cv::Scalar(250, 250, 250));
    cv::circle(b, cv::Point(20, 17), 7, C_GREEN, 1, cv::LINE_AA);
    cv::line(b, cv::Point(20, 17), cv::Point(27, 11), C_ORANGE, 1, cv::LINE_AA);
    cv::circle(b, cv::Point(20, 17), 2, C_BLUE, -1, cv::LINE_AA);
    std::string text = "circle=scale | ray=orientation | blue dot=position | count=" + std::to_string(count);
    putTextLeft(b, text, cv::Point(36, 22), 0.48, C_DARK, 1);
    return b;
}

cv::Mat renderMatchCanvas(const cv::Mat& imgA, const cv::Mat& imgB,
                          const std::vector<cv::KeyPoint>& kpA,
                          const std::vector<cv::KeyPoint>& kpB,
                          const std::vector<MatchInfo>& matches,
                          int dispH, cv::Scalar lineColor, const std::vector<uchar>* mask = nullptr,
                          cv::Scalar maskColor = cv::Scalar(60, 220, 60),
                          const std::vector<int>& highlightIdx = {}, bool drawHighlightCircles = false) {
    cv::Mat a = fitToHeight(imgA, dispH);
    cv::Mat b = fitToHeight(imgB, dispH);
    a.convertTo(a, -1, 0.78, 0.0);
    b.convertTo(b, -1, 0.78, 0.0);
    const int margin = 10;
    const int headerH = 56;
    int totalW = a.cols + b.cols + 3 * margin;
    cv::Mat canvas(headerH + dispH + margin, totalW, CV_8UC3, C_BG);
    a.copyTo(canvas(cv::Rect(margin, headerH, a.cols, a.rows)));
    b.copyTo(canvas(cv::Rect(2 * margin + a.cols, headerH, b.cols, b.rows)));

    double sa = static_cast<double>(dispH) / imgA.rows;
    double sb = static_cast<double>(dispH) / imgB.rows;
    auto ptA = [&](int idx) { return cv::Point2d(kpA[idx].pt.x * sa + margin, kpA[idx].pt.y * sa + headerH); };
    auto ptB = [&](int idx) { return cv::Point2d(kpB[idx].pt.x * sb + 2 * margin + a.cols, kpB[idx].pt.y * sb + headerH); };

    if (!mask) {
        for (const auto& m : matches) {
            cv::Point p1 = ptA(m.queryIdx), p2 = ptB(m.trainIdx);
            cv::line(canvas, p1, p2, lineColor, 1, cv::LINE_AA);
            cv::circle(canvas, p1, 2, lineColor, -1, cv::LINE_AA);
            cv::circle(canvas, p2, 2, lineColor, -1, cv::LINE_AA);
        }
    } else {
        // 先画外点（红），再画内点（绿），避免密集内点被遮盖
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i < matches.size(); ++i) {
                bool inl = (*mask)[i] != 0;
                if ((pass == 0 && inl) || (pass == 1 && !inl)) continue;
                cv::Point p1 = ptA(matches[i].queryIdx), p2 = ptB(matches[i].trainIdx);
                cv::Scalar col = inl ? maskColor : cv::Scalar(60, 60, 225);
                cv::line(canvas, p1, p2, col, 1, cv::LINE_AA);
                cv::circle(canvas, p1, 2, col, -1, cv::LINE_AA);
                cv::circle(canvas, p2, 2, col, -1, cv::LINE_AA);
            }
        }
    }

    if (drawHighlightCircles) {
        int tag = 1;
        for (int idx : highlightIdx) {
            if (idx < 0 || idx >= static_cast<int>(matches.size())) continue;
            cv::Point2d p1 = ptA(matches[idx].queryIdx), p2 = ptB(matches[idx].trainIdx);
            cv::Point p1i = p1, p2i = p2;
            cv::line(canvas, p1i, p2i, C_RED, 2, cv::LINE_AA);
            cv::Point mid(cvRound(0.5 * (p1.x + p2.x)), cvRound(0.5 * (p1.y + p2.y)));
            cv::circle(canvas, mid, 17, C_RED, 2, cv::LINE_AA);
            std::string num = std::to_string(tag++);
            putTextLeft(canvas, num, cv::Point(mid.x - 5, mid.y - 22), 0.52, C_RED, 2);
        }
    }
    return canvas;
}

void drawQuadClipped(cv::Mat& canvas, const std::vector<cv::Point2d>& quad, double ox, double oy,
                     double scale, cv::Scalar color, int thickness) {
    if (quad.size() != 4) return;
    std::vector<cv::Point> pts(4);
    for (int i = 0; i < 4; ++i) {
        double x = (quad[i].x - ox) * scale;
        double y = (quad[i].y - oy) * scale;
        x = std::max(-1e6, std::min(1e6, x));
        y = std::max(-1e6, std::min(1e6, y));
        pts[i] = cv::Point(cvRound(x), cvRound(y));
    }
    for (int i = 0; i < 4; ++i) {
        cv::Point a = pts[i], b = pts[(i + 1) % 4];
        if (cv::clipLine(cv::Rect(0, 0, canvas.cols, canvas.rows), a, b)) {
            cv::line(canvas, a, b, color, thickness, cv::LINE_AA);
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (pts[i].x >= 0 && pts[i].x < canvas.cols && pts[i].y >= 0 && pts[i].y < canvas.rows) {
            cv::circle(canvas, pts[i], 4, color, -1, cv::LINE_AA);
        }
    }
}

cv::Mat quadPanel(const cv::Mat& imgDst, const std::string& title,
                  const std::vector<std::pair<std::vector<cv::Point2d>, std::pair<cv::Scalar, int>>>& quads,
                  const std::string& line1, const std::string& line2) {
    int dispH = 560;
    cv::Mat base = fitToHeight(imgDst, dispH);
    double s = static_cast<double>(dispH) / imgDst.rows;
    for (const auto& q : quads) {
        drawQuadClipped(base, q.first, 0.0, 0.0, s, q.second.first, q.second.second);
    }
    int panelW = std::max(base.cols + 20, 540);
    int textH = 128;
    cv::Mat panel(textH + dispH + 10, panelW, CV_8UC3, C_BG);
    putTextLeft(panel, title, cv::Point(10, 24), 0.60, C_DARK, 2);
    putTextLeft(panel, line1, cv::Point(10, 50), 0.50, C_DARK, 1);
    putTextLeft(panel, line2, cv::Point(10, 74), 0.50, C_DARK, 1);
    base.copyTo(panel(cv::Rect((panelW - base.cols) / 2, textH, base.cols, base.rows)));
    return panel;
}

cv::Mat zoomCrop(const cv::Mat& img, const cv::Rect& box, int factor) {
    cv::Rect b = box & cv::Rect(0, 0, img.cols, img.rows);
    if (b.width <= 0 || b.height <= 0) return cv::Mat::zeros(10, 10, CV_8UC3);
    cv::Mat crop = img(b);
    cv::Mat up;
    cv::resize(crop, up, cv::Size(b.width * factor, b.height * factor), 0.0, 0.0, cv::INTER_NEAREST);
    return up;
}

struct LineSeries {
    std::string label;
    cv::Scalar color;
    std::vector<double> ys;
    bool square = false;
};

cv::Mat drawLineChart(const std::string& title, const std::string& xlabel, const std::string& ylabel,
                      const std::vector<LineSeries>& series, const std::vector<double>& xs,
                      double ymin, double ymax, int width = 860, int height = 520,
                      bool integerTicks = false) {
    cv::Mat img(height, width, CV_8UC3, cv::Scalar(255, 255, 255));
    // 标题与图例独立区域（位于绘图区上方，绝不遮挡曲线）
    cv::Point tsize = cv::getTextSize(title, cv::FONT_HERSHEY_SIMPLEX, 0.68, 2, nullptr);
    putTextLeft(img, title, cv::Point((width - tsize.x) / 2, 30), 0.68, C_DARK, 2);

    int legendY = 56;
    int xCur = 50;
    for (const auto& s : series) {
        cv::Point p(xCur + 7, legendY - 4);
        if (s.square) cv::rectangle(img, cv::Rect(p.x - 5, p.y - 5, 10, 10), s.color, -1, cv::LINE_AA);
        else cv::circle(img, p, 5, s.color, -1, cv::LINE_AA);
        putTextLeft(img, s.label, cv::Point(xCur + 20, legendY), 0.50, C_DARK, 1);
        int tw = cv::getTextSize(s.label, cv::FONT_HERSHEY_SIMPLEX, 0.50, 1, nullptr).width;
        xCur += tw + 48;
    }

    const int left = 80, right = 30, top = 88, bottom = 72;
    const int pw = width - left - right;
    const int ph = height - top - bottom;

    if (std::abs(ymax - ymin) < 1e-12) ymax = ymin + 1.0;
    auto mapX = [&](double x) {
        double xmin = xs.empty() ? 0.0 : xs.front();
        double xmax = xs.empty() ? 1.0 : xs.back();
        if (std::abs(xmax - xmin) < 1e-12) xmax = xmin + 1.0;
        return left + (x - xmin) / (xmax - xmin) * pw;
    };
    auto mapY = [&](double y) { return top + (ymax - y) / (ymax - ymin) * ph; };

    // 网格与 Y 轴刻度
    const int nyTicks = 5;
    for (int i = 0; i <= nyTicks; ++i) {
        double val = ymin + (ymax - ymin) * i / nyTicks;
        int py = cvRound(mapY(val));
        cv::line(img, cv::Point(left, py), cv::Point(left + pw, py), cv::Scalar(230, 230, 230), 1);
        char buf[32];
        if (integerTicks) std::snprintf(buf, sizeof(buf), "%d", static_cast<int>(std::lround(val)));
        else std::snprintf(buf, sizeof(buf), "%.2f", val);
        std::string lbl(buf);
        int tw = cv::getTextSize(lbl, cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, nullptr).width;
        putTextLeft(img, lbl, cv::Point(left - 10 - tw, py + 5), 0.45, C_DARK, 1);
    }
    // X 轴刻度（均匀显示最多 6 个）
    int nx = static_cast<int>(xs.size());
    int step = std::max(1, (nx + 5) / 6);
    double maxAbsX = 0.0;
    for (double v : xs) maxAbsX = std::max(maxAbsX, std::abs(v));
    for (int i = 0; i < nx; i += step) {
        int px = cvRound(mapX(xs[i]));
        cv::line(img, cv::Point(px, top), cv::Point(px, top + ph), cv::Scalar(235, 235, 235), 1);
        char buf[32];
        if (maxAbsX >= 100.0) std::snprintf(buf, sizeof(buf), "%.0f", xs[i]);
        else if (maxAbsX >= 10.0) std::snprintf(buf, sizeof(buf), "%.1f", xs[i]);
        else std::snprintf(buf, sizeof(buf), "%.2g", xs[i]);
        std::string lbl(buf);
        int tw = cv::getTextSize(lbl, cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, nullptr).width;
        putTextLeft(img, lbl, cv::Point(px - tw / 2, top + ph + 22), 0.45, C_DARK, 1);
    }
    cv::rectangle(img, cv::Rect(left, top, pw, ph), C_DARK, 1);

    for (const auto& s : series) {
        for (size_t i = 0; i + 1 < s.ys.size() && i + 1 < xs.size(); ++i) {
            cv::Point p1(cvRound(mapX(xs[i])), cvRound(mapY(s.ys[i])));
            cv::Point p2(cvRound(mapX(xs[i + 1])), cvRound(mapY(s.ys[i + 1])));
            cv::line(img, p1, p2, s.color, 2, cv::LINE_AA);
        }
        for (size_t i = 0; i < s.ys.size() && i < xs.size(); ++i) {
            cv::Point p(cvRound(mapX(xs[i])), cvRound(mapY(s.ys[i])));
            if (s.square) cv::rectangle(img, cv::Rect(p.x - 4, p.y - 4, 9, 9), s.color, -1, cv::LINE_AA);
            else cv::circle(img, p, 5, s.color, -1, cv::LINE_AA);
        }
    }

    putTextLeft(img, xlabel, cv::Point(left + pw / 2 - 80, height - 18), 0.52, C_DARK, 1);
    putTextLeft(img, ylabel, cv::Point(10, top - 10), 0.46, C_DARK, 1);
    return img;
}

}  // namespace

void saveImage(const std::string& path, const cv::Mat& img) {
    ensureParent(path);
    bool ok = cv::imwrite(path, img);
    if (!ok) {
        throw std::runtime_error("Image write failed: " + path);
    }
}

void plotInputSequence(const std::string& dir, const std::vector<cv::Mat>& imgs,
                       const std::vector<std::string>& names,
                       const std::vector<cv::Size>& origSizes,
                       const std::vector<double>& overlapsIouNext) {
    std::vector<cv::Mat> cols;
    for (size_t i = 0; i < imgs.size(); ++i) {
        cv::Mat thumb = fitToHeight(imgs[i], 620);
        char l1[128], l2[128], l3[128];
        std::snprintf(l1, sizeof(l1), "%s (Frame %d)", names[i].c_str(), static_cast<int>(i + 1));
        std::snprintf(l2, sizeof(l2), "raw %dx%d -> %dx%d", origSizes[i].width, origSizes[i].height,
                      imgs[i].cols, imgs[i].rows);
        if (i == imgs.size() / 2) {
            std::snprintf(l3, sizeof(l3), "MIDDLE REFERENCE FRAME");
        } else if (i + 1 < imgs.size()) {
            std::snprintf(l3, sizeof(l3), "IoU overlap with next: %.1f%%", overlapsIouNext[i] * 100.0);
        } else {
            std::snprintf(l3, sizeof(l3), "Rightmost frame (no next overlap)");
        }
        cv::Mat cap(90, std::max(thumb.cols, 390), CV_8UC3, cv::Scalar(252, 252, 252));
        putTextLeft(cap, l1, cv::Point(8, 24), 0.60, C_DARK, 2);
        putTextLeft(cap, l2, cv::Point(8, 50), 0.50, C_DARK, 1);
        putTextLeft(cap, l3, cv::Point(8, 76), 0.50, static_cast<size_t>(i) == (imgs.size() / 2) ? C_RED : C_BLUE, 1);

        cv::Mat col(thumb.rows + cap.rows, cap.cols, CV_8UC3, C_BG);
        // 在缩略图顶部再叠加基准角标（第 3 帧）
        cv::Mat tcopy = thumb.clone();
        if (i == 2) {
            cv::rectangle(tcopy, cv::Rect(2, 2, tcopy.cols - 4, tcopy.rows - 4), C_RED, 4);
        }
        tcopy.copyTo(col(cv::Rect((cap.cols - tcopy.cols) / 2, 0, tcopy.cols, tcopy.rows)));
        cap.copyTo(col(cv::Rect(0, tcopy.rows, cap.cols, cap.rows)));
        cols.push_back(col);
    }
    saveImage(joinPath(dir, "input_thumbnails.png"), hconcatWithGap(cols, 12));
}

void plotKeypoints(const std::string& dir, const std::vector<cv::Mat>& imgs,
                   const std::vector<std::vector<cv::KeyPoint>>& kps,
                   const std::vector<std::string>& labels) {
    std::vector<cv::Mat> thumbs;
    for (size_t i = 0; i < imgs.size(); ++i) {
        cv::Mat full = imgs[i].clone();
        drawRichKeypoints(full, kps[i]);
        std::string stem = "keypoints_" + labels[i].substr(0, labels[i].find(' '));
        ensureDir(joinPath(dir, "details"));
        saveImage(joinPath(dir, joinPath("details", stem + ".png")), full);

        cv::Mat small = fitToHeight(full, 640);
        cv::Mat legend = keypointLegendBar(small.cols, kps[i].size());
        cv::Mat hdr = makeBanner(small.cols, 40, labels[i]);
        cv::Mat col;
        std::vector<cv::Mat> parts = {hdr, small, legend};
        cv::Mat tmp(small.rows + hdr.rows + legend.rows, small.cols, CV_8UC3, C_BG);
        int y = 0;
        for (const auto& p : parts) { p.copyTo(tmp(cv::Rect(0, y, p.cols, p.rows))); y += p.rows; }
        col = tmp;
        thumbs.push_back(col);
    }
    saveImage(joinPath(dir, "keypoints.png"), hconcatWithGap(thumbs, 10));

    // 基准帧局部 3 倍放大，清晰展示特征尺度圆圈和主方向线
    if (imgs.size() >= 3) {
        cv::Mat full = imgs[2].clone();
        drawRichKeypoints(full, kps[2]);
        cv::Rect zbox(cvRound(imgs[2].cols * 0.12), cvRound(imgs[2].rows * 0.30), 230, 175);
        cv::Mat zoom = zoomCrop(full, zbox, 3);
        cv::Mat cap = makeBanner(zoom.cols, 44, "Frame 3 SIFT keypoints zoom 3x (scale circles + orientation rays)");
        saveImage(joinPath(dir, "keypoints_zoom.png"), vconcatWithGap({cap, zoom}, 4));
    }
}

void plotKeypointsComparison(const std::string& path, const cv::Mat& img,
                             const std::vector<cv::KeyPoint>& kpA, const std::string& labelA,
                             const std::vector<cv::KeyPoint>& kpB, const std::string& labelB) {
    cv::Mat a = img.clone(), b = img.clone();
    drawRichKeypoints(a, kpA);
    drawRichKeypoints(b, kpB);
    cv::Mat sa = fitToHeight(a, 680), sb = fitToHeight(b, 680);
    std::vector<cv::Mat> cols;
    for (int k = 0; k < 2; ++k) {
        cv::Mat s = k == 0 ? sa : sb;
        const std::string& lb = k == 0 ? labelA : labelB;
        size_t cnt = k == 0 ? kpA.size() : kpB.size();
        cv::Mat hdr = makeBanner(s.cols, 38, lb);
        cv::Mat lg = keypointLegendBar(s.cols, cnt);
        cv::Mat col(s.rows + hdr.rows + lg.rows, s.cols, CV_8UC3, C_BG);
        hdr.copyTo(col(cv::Rect(0, 0, hdr.cols, hdr.rows)));
        s.copyTo(col(cv::Rect(0, hdr.rows, s.cols, s.rows)));
        lg.copyTo(col(cv::Rect(0, hdr.rows + s.rows, lg.cols, lg.rows)));
        cols.push_back(col);
    }
    saveImage(path, hconcatWithGap(cols, 12));
}

void plotMatchesSuite(const std::string& dir, const std::vector<PairVisData>& pairs, double finalRatio) {
    ensureDir(joinPath(dir, "details"));
    std::vector<cv::Mat> compareRows;
    std::vector<cv::Mat> coarsePanels;

    for (size_t i = 0; i < pairs.size(); ++i) {
        const auto& p = pairs[i];
        // 单对高清：左粗匹配（红圈标误匹配）右精匹配
        cv::Mat cFull = renderMatchCanvas(p.imgA, p.imgB, p.kpA, p.kpB, p.coarse, 640,
                                          cv::Scalar(210, 170, 70), nullptr, C_GREEN,
                                          p.coarseMismatchIdx, true);
        cv::Mat rFull = renderMatchCanvas(p.imgA, p.imgB, p.kpA, p.kpB, p.refined, 640,
                                          C_CYAN);
        cv::Mat hc(80, cFull.cols, CV_8UC3, C_BG);
        char cb1[160], cb2[160];
        std::snprintf(cb1, sizeof(cb1), "Scheme A coarse NN matches: %d (red circles 1-6 = typical wrong matches)", static_cast<int>(p.coarse.size()));
        std::snprintf(cb2, sizeof(cb2), "%s | longer lines & off-direction lines circled", p.pairLabel.c_str());
        putTextLeft(hc, cb1, cv::Point(10, 28), 0.55, C_RED, 2);
        putTextLeft(hc, cb2, cv::Point(10, 56), 0.48, C_DARK, 1);
        cv::Mat cPanel = vconcatWithGap({hc, cFull}, 0);

        cv::Mat hr(80, rFull.cols, CV_8UC3, C_BG);
        char rb1[160], rb2[160];
        std::snprintf(rb1, sizeof(rb1), "Scheme B Lowe ratio r=%.2f: %d matches", finalRatio, static_cast<int>(p.refined.size()));
        std::snprintf(rb2, sizeof(rb2), "RANSAC inliers %d / %d (%.1f%%), mean err %.3f px",
                      p.ransac.inliers, static_cast<int>(p.refined.size()),
                      p.ransac.inlierRatio * 100.0, p.ransac.meanReprojErr);
        putTextLeft(hr, rb1, cv::Point(10, 28), 0.55, C_BLUE, 2);
        putTextLeft(hr, rb2, cv::Point(10, 56), 0.48, C_DARK, 1);
        cv::Mat rPanel = vconcatWithGap({hr, rFull}, 0);

        saveImage(joinPath(dir, joinPath("details", p.fileStem + "_matches_compare.png")),
                  hconcatWithGap({cPanel, rPanel}, 14));

        // 粗匹配单独标注面板（带红圈）
        saveImage(joinPath(dir, joinPath("details", p.fileStem + "_coarse_annotated.png")), cPanel);
        coarsePanels.push_back(cFull);

        // 总览缩略行：左粗右精
        cv::Mat cThumb = fitToHeight(cPanel, 420);
        cv::Mat rThumb = fitToHeight(rPanel, 420);
        cv::Mat rowHdr = makeBanner(cThumb.cols + rThumb.cols + 40, 36,
                                    p.pairLabel + "  |  left: Scheme A coarse (red circles)  |  right: Scheme B refined");
        compareRows.push_back(vconcatWithGap({rowHdr, hconcatWithGap({cThumb, rThumb}, 10)}, 2));

        // 内点外点高清图
        cv::Mat io = renderMatchCanvas(p.imgA, p.imgB, p.kpA, p.kpB, p.refined, 640,
                                       C_GREEN, &p.ransac.inlierMask, C_GREEN);
        cv::Mat ioh(64, io.cols, CV_8UC3, C_BG);
        char io1[180];
        std::snprintf(io1, sizeof(io1), "%s: GREEN=inliers %d, RED=outliers %d (inlier ratio %.2f%%)",
                      p.pairLabel.c_str(), p.ransac.inliers,
                      static_cast<int>(p.refined.size()) - p.ransac.inliers, p.ransac.inlierRatio * 100.0);
        putTextLeft(ioh, io1, cv::Point(10, 25), 0.55, C_GREEN, 2);
        putTextLeft(ioh, "Self normalized DLT + RANSAC (t=3.0 px) on Scheme B refined matches", cv::Point(10, 50), 0.48, C_DARK, 1);
        saveImage(joinPath(dir, joinPath("details", p.fileStem + "_inliers_outliers.png")),
                  vconcatWithGap({ioh, io}, 0));
    }

    saveImage(joinPath(dir, "matches_compare.png"), vconcatWithGap(compareRows, 10));

    // 粗匹配 2x2 缩略总览（红圈误匹配标注）
    std::vector<cv::Mat> c2x2;
    for (int r = 0; r < 2 && 2 * r + 1 < static_cast<int>(pairs.size()); ++r) {
        std::vector<cv::Mat> cells;
        for (int k = 0; k < 2; ++k) {
            int idx = 2 * r + k;
            cv::Mat s = fitToHeight(coarsePanels[idx], 440);
            cv::Mat hdr = makeBanner(s.cols, 36, pairs[idx].pairLabel + "  Scheme A coarse m=" + std::to_string(pairs[idx].coarse.size()));
            cv::Mat cell(s.rows + hdr.rows, s.cols, CV_8UC3, C_BG);
            hdr.copyTo(cell(cv::Rect(0, 0, hdr.cols, hdr.rows)));
            s.copyTo(cell(cv::Rect(0, hdr.rows, s.cols, s.rows)));
            cells.push_back(cell);
        }
        c2x2.push_back(hconcatWithGap(cells, 12));
    }
    if (!c2x2.empty()) {
        cv::Mat title = makeBanner(c2x2[0].cols, 44,
                                   "Scheme A coarse matching (red circles 1-6 per pair mark obvious wrong matches)");
        cv::Mat all = vconcatWithGap(c2x2, 12);
        cv::Mat out = vconcatWithGap({title, all}, 8);
        saveImage(joinPath(dir, "coarse_matches_annotated.png"), out);
    }
}

void plotRatioSampleCompare(const std::string& path, const PairVisData& p,
                            const std::vector<double>& ratios,
                            const std::vector<std::vector<MatchInfo>>& matchesPerR) {
    std::vector<cv::Mat> cols;
    for (size_t k = 0; k < ratios.size(); ++k) {
        cv::Mat mc = renderMatchCanvas(p.imgA, p.imgB, p.kpA, p.kpB, matchesPerR[k], 520, C_CYAN);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "r = %.2f : %d matches", ratios[k], static_cast<int>(matchesPerR[k].size()));
        cv::Mat hdr = makeBanner(mc.cols, 38, buf);
        cv::Mat col(mc.rows + hdr.rows, mc.cols, CV_8UC3, C_BG);
        hdr.copyTo(col(cv::Rect(0, 0, hdr.cols, hdr.rows)));
        mc.copyTo(col(cv::Rect(0, hdr.rows, mc.cols, mc.rows)));
        cols.push_back(col);
    }
    cv::Mat title = makeBanner(cols[0].cols * cols.size() + 20, 38,
                               "Lowe ratio threshold comparison on " + p.pairLabel + " (loose r keeps wrong matches)");
    saveImage(path, vconcatWithGap({title, hconcatWithGap(cols, 8)}, 4));
}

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
                          const std::vector<cv::Mat>& allPairDstImgs) {
    std::string blueRef = "Blue = RANSAC reference box | Green = self RANSAC | Cyan = OpenCV RANSAC";
    cv::Mat pLS = quadPanel(imgDst, "LS (no outlier removal) yellow",
                            {{quadLS, {C_YELLOW, 3}}, {quadRansac, {C_BLUE, 2}}},
                            ("LS mean err(all matches) = " + fmt1(errAllLS) + " px"),
                            "Quad corners can fly far off image (coords in CSV)");
    cv::Mat p4 = quadPanel(imgDst, "4-point direct solve orange",
                           {{quad4pt, {C_ORANGE, 3}}, {quadRansac, {C_BLUE, 2}}},
                           "Minimal 4-point sample (no voting)",
                           "Sensitive to 1 wrong pair in the sample");
    cv::Mat pR = quadPanel(imgDst, "Self RANSAC green vs OpenCV cyan",
                           {{quadRansac, {C_GREEN, 3}}, {quadCv, {C_CYAN, 2}}},
                           ("RANSAC inlier mean err = " + fmt2(errInlierRansac) + " px"),
                           "Green & cyan boxes nearly overlap");
    cv::Mat pAll = quadPanel(imgDst, "All boxes overlay on target frame",
                             {{quadLS, {C_YELLOW, 2}}, {quad4pt, {C_ORANGE, 2}},
                              {quadRansac, {C_GREEN, 3}}, {quadCv, {C_CYAN, 2}}},
                             "Green=clean RANSAC quad; yellow/orange distorted",
                             blueRef.substr(0, 42));

    cv::Mat row1 = hconcatWithGap({pLS, p4}, 14);
    cv::Mat row2 = hconcatWithGap({pR, pAll}, 14);
    cv::Mat title = makeBanner(std::max(row1.cols, row2.cols), 44,
                               "3.3 Outlier robustness on " + pairTitle + " (corner projection boxes on target image)");
    saveImage(joinPath(dir, "ransac_vs_ls.png"), vconcatWithGap({title, row1, row2}, 10));

    // 打印 LS 与 RANSAC 四角的精确像素坐标到一张文字信息图，避免框飞出画面时看不到
    cv::Mat coordsImg(220, 1060, CV_8UC3, C_BG);
    putTextLeft(coordsImg, "Projected source corners in target coordinates (x, y) [px]:", cv::Point(12, 26), 0.58, C_DARK, 2);
    auto writeQuadLine = [&](int row, const std::string& name, const std::vector<cv::Point2d>& q, cv::Scalar col) {
        std::string s = name + ": ";
        for (size_t i = 0; i < q.size() && i < 4; ++i) {
            char b[64];
            std::snprintf(b, sizeof(b), "(%.0f, %.0f) ", q[i].x, q[i].y);
            s += b;
        }
        putTextLeft(coordsImg, s, cv::Point(12, 62 + row * 36), 0.50, col, 1);
    };
    writeQuadLine(0, "RANSAC self", quadRansac, C_GREEN);
    writeQuadLine(1, "RANSAC cv  ", quadCv, C_BLUE);
    writeQuadLine(2, "LS all pts ", quadLS, C_ORANGE);
    writeQuadLine(3, "4pt direct ", quad4pt, C_RED);
    saveImage(joinPath(dir, "details/ransac_vs_ls_quad_coords.png"), coordsImg);

    // 4 对相邻各自的 LS vs RANSAC 框对比总览
    std::vector<cv::Mat> smallRows;
    for (size_t i = 0; i < allPairDstImgs.size(); ++i) {
        cv::Mat base = fitToHeight(allPairDstImgs[i], 480);
        double s = static_cast<double>(base.rows) / allPairDstImgs[i].rows;
        drawQuadClipped(base, allPairQuadsLs[i], 0.0, 0.0, s, C_YELLOW, 3);
        drawQuadClipped(base, allPairQuadsR[i], 0.0, 0.0, s, C_GREEN, 2);
        cv::Mat hdr = makeBanner(base.cols, 38, allPairNames[i] + " (Y=LS, G=RANSAC)");
        cv::Mat cell = vconcatWithGap({hdr, base}, 0);
        smallRows.push_back(cell);
    }
    if (smallRows.size() == 4) {
        cv::Mat g1 = hconcatWithGap({smallRows[0], smallRows[1]}, 12);
        cv::Mat g2 = hconcatWithGap({smallRows[2], smallRows[3]}, 12);
        saveImage(joinPath(dir, "details/ransac_vs_ls_all_pairs.png"), vconcatWithGap({g1, g2}, 12));
    }

    // 粗差未剔除 vs RANSAC 的实际全景拼接破坏对比（局部 3 倍放大）
    if (!lsStitchFull.empty() && !ransacStitchFull.empty()) {
        cv::Mat zLS = zoomCrop(lsStitchFull, stitchZoomBox, 2);
        cv::Mat zR = zoomCrop(ransacStitchFull, stitchZoomBox, 2);
        int tw = std::max(zLS.cols, zR.cols);
        cv::Mat h1 = makeBanner(tw, 36, "Stitch with LS homography (contaminated by outliers)");
        cv::Mat h2 = makeBanner(tw, 36, "Stitch with RANSAC homography (outliers rejected)");
        saveImage(joinPath(dir, "ransac_vs_ls_stitch.png"),
                  vconcatWithGap({h1, zLS, h2, zR}, 6));
    }
}

void plotBaselineBoxes(const std::string& path,
                       const std::vector<std::vector<std::vector<cv::Point2d>>>& quadsPerRef,
                       const std::vector<cv::Size>& canvasSizes,
                       const std::vector<std::string>& refTitles) {
    std::vector<cv::Mat> panels;
    const cv::Scalar colors[5] = {C_BLUE, C_ORANGE, C_GREEN, C_PURPLE, C_RED};
    for (size_t k = 0; k < quadsPerRef.size(); ++k) {
        int W = canvasSizes[k].width, H = canvasSizes[k].height;
        // 把投影多边形画在白底图上（统一按画布外接框归一化到固定面板宽，旁边标注真实尺寸）
        int dispW = 900;
        double s = static_cast<double>(dispW) / std::max(1, W);
        int dispH = static_cast<int>(std::lround(H * s));
        cv::Mat canvas(dispH + 10, dispW + 20, CV_8UC3, cv::Scalar(255, 255, 255));
        // 画坐标网格线
        for (int gx = 0; gx < dispW; gx += 100) cv::line(canvas, cv::Point(gx + 10, 5), cv::Point(gx + 10, dispH + 5), cv::Scalar(240, 240, 240), 1);
        for (size_t i = 0; i < quadsPerRef[k].size(); ++i) {
            drawQuadClipped(canvas, quadsPerRef[k][i], -10.0 / s, -5.0 / s, s, colors[i % 5], 2);
            // 在每幅图投影中心写帧编号 i+1
            const auto& q = quadsPerRef[k][i];
            double cx = 0, cy = 0;
            for (const auto& p : q) { cx += p.x; cy += p.y; }
            cx /= q.size(); cy /= q.size();
            std::string tag = "F" + std::to_string(i + 1);
            putTextLeft(canvas, tag, cv::Point(cvRound(cx * s) + 10, cvRound(cy * s) + 5), 0.55, colors[i % 5], 2);
        }
        char l1[128], l2[128];
        std::snprintf(l1, sizeof(l1), "%s -> canvas %dx%d (%.2f MP)", refTitles[k].c_str(), W, H, W * H / 1e6);
        std::snprintf(l2, sizeof(l2), "F1..F5 outlines in reference coordinate system (with T shift)");
        cv::Mat hdr(64, canvas.cols, CV_8UC3, C_BG);
        putTextLeft(hdr, l1, cv::Point(10, 25), 0.56, C_DARK, 2);
        putTextLeft(hdr, l2, cv::Point(10, 50), 0.45, C_DARK, 1);
        panels.push_back(vconcatWithGap({hdr, canvas}, 2));
    }
    saveImage(path, vconcatWithGap(panels, 12));
}

void plotSeamAnalysis(const std::string& dir, const cv::Mat& panoOverwrite,
                      const cv::Mat& panoFeather,
                      const std::vector<cv::Rect>& seamBoxes,
                      const std::vector<std::string>& seamLabels,
                      const std::vector<double>& seamMads,
                      const std::vector<double>& profileOverwrite,
                      const std::vector<double>& profileFeather,
                      int scanX0, int scanY) {
    cv::Mat labeled = panoOverwrite.clone();
    const cv::Scalar boxColors[3] = {C_RED, C_GREEN, C_BLUE};
    for (size_t i = 0; i < seamBoxes.size(); ++i) {
        cv::Scalar c = boxColors[i % 3];
        cv::rectangle(labeled, seamBoxes[i], c, 4, cv::LINE_AA);
        cv::rectangle(labeled, cv::Rect(seamBoxes[i].x, std::max(0, seamBoxes[i].y - 34), 70, 30), c, -1);
        putTextLeft(labeled, "R" + std::to_string(i + 1), cv::Point(seamBoxes[i].x + 10, std::max(22, seamBoxes[i].y - 12)), 0.75, cv::Scalar(255, 255, 255), 2);
    }
    // 画出灰度扫描线位置（黄色细线）
    cv::line(labeled, cv::Point(seamBoxes.empty() ? 0 : seamBoxes[0].x, scanY),
             cv::Point(std::min(panoOverwrite.cols - 1, (seamBoxes.empty() ? 600 : seamBoxes[0].x + seamBoxes[0].width)), scanY),
             C_YELLOW, 2);
    saveImage(joinPath(dir, "panorama_labeled.png"), labeled);

    // 接缝局部 3 倍最近邻放大：左直接覆盖，右羽化融合
    std::vector<cv::Mat> rows;
    for (size_t i = 0; i < seamBoxes.size(); ++i) {
        cv::Mat zO = zoomCrop(panoOverwrite, seamBoxes[i], 3);
        cv::Mat zF = zoomCrop(panoFeather, seamBoxes[i], 3);
        int cw = std::max(zO.cols, zF.cols);
        int panelW = std::max(cw, 540);
        std::string shortTag = "R" + std::to_string(i + 1);
        std::string lO = shortTag + " Direct overwrite (3x NN)";
        char fb[96];
        std::snprintf(fb, sizeof(fb), " | local MAD=%.2f gray", i < seamMads.size() ? seamMads[i] : 0.0);
        std::string lF = shortTag + " Feather blend" + std::string(fb);
        cv::Mat hdrO = makeBanner(panelW, 38, lO);
        cv::Mat hdrF = makeBanner(panelW, 38, lF);
        cv::Mat colO = vconcatWithGap({hdrO, zO}, 2);
        cv::Mat colF = vconcatWithGap({hdrF, zF}, 2);
        rows.push_back(hconcatWithGap({colO, colF}, 14));
    }
    saveImage(joinPath(dir, "seam_zoom.png"), vconcatWithGap(rows, 14));

    // 绘制接缝处亮度阶跃的扫描线剖面对比（直接用真实灰度数组）
    if (!profileOverwrite.empty()) {
        std::vector<double> xs;
        for (size_t i = 0; i < profileOverwrite.size(); ++i) xs.push_back(scanX0 + static_cast<double>(i));
        double mn = 255, mx = 0;
        for (double v : profileOverwrite) { mn = std::min(mn, v); mx = std::max(mx, v); }
        for (double v : profileFeather) { mn = std::min(mn, v); mx = std::max(mx, v); }
        double pad = std::max(5.0, (mx - mn) * 0.15);
        LineSeries s1{"Direct overwrite", C_RED, profileOverwrite, false};
        LineSeries s2{"Feather blend", C_BLUE, profileFeather, true};
        cv::Mat ch = drawLineChart("Horizontal gray profile crossing a seam (y=" + std::to_string(scanY) + ")",
                                   "X coordinate in panorama (px)", "Gray",
                                   {s1, s2}, xs, std::max(0.0, mn - pad), std::min(255.0, mx + pad), 960, 520);
        saveImage(joinPath(dir, "seam_scanline_profile.png"), ch);
    }
}

void plotWarpComparison(const std::string& dir, const cv::Mat& selfPano, const cv::Mat& selfMask,
                        const cv::Mat& cvPano, const cv::Mat& cvMask,
                        double maeVal, double psnrVal, const cv::Rect& zoomBox) {
    // 计算绝对差热图（共同有效区放大 5 倍显示，非共同有效区标灰）
    cv::Mat diff(selfPano.size(), CV_8UC3, cv::Scalar(220, 220, 220));
    for (int y = 0; y < selfPano.rows; ++y) {
        const uchar* m1 = selfMask.ptr<uchar>(y);
        const uchar* m2 = cvMask.ptr<uchar>(y);
        const cv::Vec3b* a = selfPano.ptr<cv::Vec3b>(y);
        const cv::Vec3b* b = cvPano.ptr<cv::Vec3b>(y);
        cv::Vec3b* d = diff.ptr<cv::Vec3b>(y);
        for (int x = 0; x < selfPano.cols; ++x) {
            if (m1[x] && m2[x]) {
                for (int c = 0; c < 3; ++c) d[x][c] = cv::saturate_cast<uchar>(std::abs(int(a[x][c]) - int(b[x][c])) * 5);
            }
        }
    }
    saveImage(joinPath(dir, "panorama_self_bilinear.png"), selfPano);

    cv::Mat zSelf = zoomCrop(selfPano, zoomBox, 2);
    cv::Mat zCv = zoomCrop(cvPano, zoomBox, 2);
    cv::Mat zDiff = zoomCrop(diff, zoomBox, 2);

    char info[180];
    std::snprintf(info, sizeof(info), "Self bilinear vs OpenCV INTER_LINEAR (common valid area): MAE = %.4f gray levels, PSNR = %.2f dB", maeVal, psnrVal);
    cv::Mat hdr = makeBanner(std::max(selfPano.cols / 2, zSelf.cols * 2 + 30), 44, info);
    cv::Mat row1 = hconcatWithGap({fitToHeight(selfPano, 460), fitToHeight(cvPano, 460)}, 12);
    cv::Mat row1Title = makeBanner(row1.cols, 32, "Left: Self inverse-map bilinear warp      |      Right: OpenCV warpPerspective (INTER_LINEAR)");
    cv::Mat row2 = hconcatWithGap({zSelf, zCv, zDiff}, 10);
    cv::Mat row2Title = makeBanner(row2.cols, 32, "2x zoom: Self bilinear          |          OpenCV linear          |          |diff| x5 (gray=non-overlap)");
    saveImage(joinPath(dir, "warp_self_vs_cv.png"), vconcatWithGap({hdr, row1Title, row1, row2Title, row2}, 6));
}

void plotOrderDebug(const std::string& trialsDir,
                    const cv::Mat& wrongPano, const cv::Mat& rightPano,
                    const std::string& wrongInfo, const std::string& rightInfo,
                    const std::vector<std::vector<double>>& inlierMatrix,
                    const std::vector<std::vector<double>>& ratioMatrix,
                    const std::vector<std::string>& labels) {
    int W = 1500;
    cv::Mat wImg = fitToHeight(wrongPano, static_cast<int>(std::lround(wrongPano.rows * (static_cast<double>(W) / wrongPano.cols))));
    cv::Mat rImg = fitToHeight(rightPano, static_cast<int>(std::lround(rightPano.rows * (static_cast<double>(W) / rightPano.cols))));
    // fitToHeight 这里按目标高度，直接用缩放系数求统一宽度
    auto toWidth = [&](const cv::Mat& m, int targetW) {
        double s = static_cast<double>(targetW) / m.cols;
        cv::Mat out;
        cv::resize(m, out, cv::Size(targetW, static_cast<int>(std::lround(m.rows * s))), 0.0, 0.0, cv::INTER_AREA);
        return out;
    };
    wImg = toWidth(wrongPano, W);
    rImg = toWidth(rightPano, W);

    cv::Mat wh(70, W, CV_8UC3, C_BG);
    putTextLeft(wh, "TRIAL 0A: Wrong order (upload order 4,5,6,7,8) - panorama breaks", cv::Point(12, 26), 0.65, C_RED, 2);
    putTextLeft(wh, wrongInfo, cv::Point(12, 54), 0.50, C_DARK, 1);
    cv::Mat rh(70, W, CV_8UC3, C_BG);
    putTextLeft(rh, "AFTER FIX: Spatial left-to-right order (6,4,5,7,8 -> view1..view5) - clean stitch", cv::Point(12, 26), 0.65, C_GREEN, 2);
    putTextLeft(rh, rightInfo, cv::Point(12, 54), 0.50, C_DARK, 1);

    saveImage(joinPath(trialsDir, "trial0_order_debug.png"), vconcatWithGap({wh, wImg, rh, rImg}, 8));

    // 画 5x5 两两 RANSAC 内点数矩阵热力图（呈三对角带状说明空间相邻）
    const int n = static_cast<int>(labels.size());
    double maxV = 1.0;
    for (const auto& row : inlierMatrix) for (double v : row) maxV = std::max(maxV, v);
    const int cell = 150, padL = 110, padT = 96, padR = 30, padB = 40;
    int cw = padL + n * cell + padR, ch = padT + n * cell + padB;
    cv::Mat hm(ch, cw, CV_8UC3, C_BG);
    putTextLeft(hm, "Pairwise RANSAC inlier count matrix (banded structure -> true order)", cv::Point(16, 30), 0.62, C_DARK, 2);
    putTextLeft(hm, "Cell value: inliers / ratio-matches (inlier ratio). Diagonal = self (gray).", cv::Point(16, 58), 0.48, C_DARK, 1);
    for (int i = 0; i < n; ++i) {
        putTextLeft(hm, labels[i], cv::Point(padL + i * cell + 20, padT - 14), 0.50, C_DARK, 2);
        putTextLeft(hm, labels[i], cv::Point(14, padT + i * cell + cell / 2 + 6), 0.50, C_DARK, 2);
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            cv::Rect r(padL + j * cell + 4, padT + i * cell + 4, cell - 8, cell - 8);
            if (i == j) {
                cv::rectangle(hm, r, cv::Scalar(210, 210, 210), -1);
                putTextLeft(hm, "self", cv::Point(r.x + 45, r.y + 60), 0.58, C_DARK, 1);
            } else {
                double ratio = ratioMatrix[i][j];
                int intensity = cvRound(255 - 175 * std::min(1.0, ratio / 0.9));
                cv::Scalar bg(intensity, intensity, 255); // 内点率越高越鲜红
                cv::rectangle(hm, r, bg, -1);
                char b1[32], b2[32];
                std::snprintf(b1, sizeof(b1), "%d", static_cast<int>(std::lround(inlierMatrix[i][j])));
                std::snprintf(b2, sizeof(b2), "%.0f%%", ratio * 100.0);
                cv::Scalar fg = ratio > 0.35 ? cv::Scalar(255, 255, 255) : C_DARK;
                putTextLeft(hm, b1, cv::Point(r.x + 45, r.y + 52), 0.72, fg, 2);
                putTextLeft(hm, b2, cv::Point(r.x + 46, r.y + 96), 0.50, fg, 1);
            }
        }
    }
    (void)maxV;
    saveImage(joinPath(trialsDir, "pairwise_inlier_matrix.png"), hm);
}

void plotRatioCurve(const std::string& path, const std::vector<double>& rVals,
                    const std::vector<double>& meanGood, const std::vector<double>& meanInliers,
                    const std::vector<double>& meanInlierRatio) {
    LineSeries s1{"Mean refined matches", C_BLUE, meanGood, false};
    LineSeries s2{"Mean RANSAC inliers", C_GREEN, meanInliers, true};
    double mx = 10.0;
    for (double v : meanGood) mx = std::max(mx, v);
    cv::Mat c1 = drawLineChart("Effect of Lowe ratio threshold r (4 pairs mean)",
                               "Lowe ratio threshold r", "Matches",
                               {s1, s2}, rVals, 0.0, mx * 1.12, 900, 500, true);
    LineSeries r1{"Mean inlier ratio", C_RED, meanInlierRatio, false};
    cv::Mat c2 = drawLineChart("Inlier ratio vs Lowe ratio threshold r",
                               "Lowe ratio threshold r", "Inlier ratio",
                               {r1}, rVals, 0.0, 1.0, 820, 500);
    saveImage(path, hconcatWithGap({c1, c2}, 14, cv::Scalar(255, 255, 255)));
}

void plotRansacThresholdCurve(const std::string& path, const std::vector<double>& thVals,
                              const std::vector<double>& meanInliers,
                              const std::vector<double>& meanInlierRatio,
                              const std::vector<double>& meanReprojErr) {
    LineSeries s1{"Mean inliers", C_BLUE, meanInliers, false};
    double mx = 10.0;
    for (double v : meanInliers) mx = std::max(mx, v);
    cv::Mat c1 = drawLineChart("Inlier count vs RANSAC threshold t", "Distance threshold t (px)", "Inliers",
                               {s1}, thVals, 0.0, mx * 1.15, 860, 500, true);
    LineSeries s2{"Mean reproj error on inliers", C_RED, meanReprojErr, true};
    double emx = 1.0;
    for (double v : meanReprojErr) emx = std::max(emx, v);
    cv::Mat c2 = drawLineChart("Inlier mean reprojection error vs t", "Distance threshold t (px)", "Error (px)",
                               {s2}, thVals, 0.0, emx * 1.2, 860, 500);
    (void)meanInlierRatio;
    saveImage(path, hconcatWithGap({c1, c2}, 14, cv::Scalar(255, 255, 255)));
}

void plotScaleTrials(const std::string& path, const std::vector<int>& longSides,
                     const std::vector<double>& meanKp, const std::vector<double>& meanInliers,
                     const std::vector<double>& detectMsTotal) {
    std::vector<double> xs;
    for (int v : longSides) xs.push_back(v);
    LineSeries s1{"Mean keypoints per frame", C_BLUE, meanKp, false};
    double mx = 10;
    for (double v : meanKp) mx = std::max(mx, v);
    cv::Mat c1 = drawLineChart("Keypoint count vs image long side", "Long side (px)", "Keypoints",
                               {s1}, xs, 0.0, mx * 1.15, 840, 480, true);
    double m2 = 10;
    for (double v : meanInliers) m2 = std::max(m2, v);
    double mt = 1.0;
    for (double v : detectMsTotal) mt = std::max(mt, v);
    cv::Mat c2 = drawLineChart("Inliers & SIFT time vs long side", "Long side (px)", "Inliers / time(ms)",
                               {LineSeries{"Mean RANSAC inliers", C_GREEN, meanInliers, true},
                                LineSeries{"SIFT total ms", C_ORANGE, detectMsTotal, false}},
                               xs, 0.0, std::max(m2, mt) * 1.2, 840, 480, true);
    saveImage(path, hconcatWithGap({c1, c2}, 14, cv::Scalar(255, 255, 255)));
}


void plotPanoPairCompare(const std::string& path, const cv::Mat& panoA, const cv::Mat& maskA,
                         const cv::Mat& panoB, const cv::Mat& maskB, const std::string& titleA,
                         const std::string& titleB, double maeVal, double psnrVal, const cv::Rect& zoomBox) {
    cv::Mat diff(panoA.size(), CV_8UC3, cv::Scalar(220, 220, 220));
    for (int y = 0; y < panoA.rows; ++y) {
        const uchar* m1 = maskA.ptr<uchar>(y);
        const uchar* m2 = maskB.ptr<uchar>(y);
        const cv::Vec3b* a = panoA.ptr<cv::Vec3b>(y);
        const cv::Vec3b* b = panoB.ptr<cv::Vec3b>(y);
        cv::Vec3b* d = diff.ptr<cv::Vec3b>(y);
        for (int x = 0; x < panoA.cols; ++x) {
            if (m1[x] && m2[x]) {
                for (int ch = 0; ch < 3; ++ch) d[x][ch] = cv::saturate_cast<uchar>(std::abs(int(a[x][ch]) - int(b[x][ch])) * 4);
            }
        }
    }
    char info[220];
    std::snprintf(info, sizeof(info), "Self DLT+RANSAC chain vs OpenCV findHomography chain (same canvas & warp): MAE=%.4f, PSNR=%.2f dB", maeVal, psnrVal);
    cv::Mat hdr = makeBanner(std::max(panoA.cols, 1400), 44, info);
    cv::Mat row1 = hconcatWithGap({fitToHeight(panoA, 470), fitToHeight(panoB, 470)}, 12);
    cv::Mat row1Title = makeBanner(row1.cols, 32, "Left: Self DLT+RANSAC panorama      |      Right: OpenCV findHomography panorama");
    cv::Mat row2 = hconcatWithGap({zoomCrop(panoA, zoomBox, 2), zoomCrop(panoB, zoomBox, 2), zoomCrop(diff, zoomBox, 2)}, 10);
    cv::Mat row2Title = makeBanner(row2.cols, 32, "2x zoom: Self H      |      OpenCV H      |      |diff| x4 (gray=non-overlap)");
    (void)titleA; (void)titleB; (void)maskB;
    saveImage(path, vconcatWithGap({hdr, row1Title, row1, row2Title, row2}, 6));
}

void plotPanoramaComparison(const std::string& path,
                            const std::vector<cv::Mat>& panos,
                            const std::vector<std::string>& titles,
                            const std::vector<std::string>& subtitles) {
    std::vector<cv::Mat> rows;
    int W = 1600;
    for (size_t i = 0; i < panos.size(); ++i) {
        double s = static_cast<double>(W) / panos[i].cols;
        cv::Mat r;
        cv::resize(panos[i], r, cv::Size(W, static_cast<int>(std::lround(panos[i].rows * s))), 0.0, 0.0, cv::INTER_AREA);
        cv::Mat hdr(64, W, CV_8UC3, C_BG);
        putTextLeft(hdr, titles[i], cv::Point(12, 25), 0.62, C_DARK, 2);
        putTextLeft(hdr, subtitles[i], cv::Point(12, 52), 0.48, C_DARK, 1);
        rows.push_back(vconcatWithGap({hdr, r}, 0));
    }
    saveImage(path, vconcatWithGap(rows, 12));
}

}  // namespace stitch
