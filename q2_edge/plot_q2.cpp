#include "plot_q2.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
cv::Mat grid(const std::vector<cv::Mat>& images, const std::vector<std::string>& titles,
             int cols, cv::Size size, int interpolation) {
    int w = size.width + 12, h = size.height + 42;
    cv::Mat3b canvas(h * (images.size()/cols), w * cols, cv::Vec3b(28,25,22));
    for (int i = 0; i < int(images.size()); ++i) {
        int x = i%cols*w + 6, y = i/cols*h;
        cv::Mat tile;
        cv::resize(images[i], tile, size, 0, 0, interpolation);
        if (tile.channels() == 1) cv::cvtColor(tile, tile, cv::COLOR_GRAY2BGR);
        tile.copyTo(canvas(cv::Rect(x,y+34,size.width,size.height)));
        cv::putText(canvas, titles[i], {x+2,y+23}, cv::FONT_HERSHEY_SIMPLEX,
                    0.56, cv::Scalar(247,226,203), 1, cv::LINE_AA);
    }
    return canvas;
}

cv::Mat3b overlay(const cv::Mat1b& src, const cv::Mat1b& edges) {
    cv::Mat3b color(src.size());
    cv::cvtColor(src, color, cv::COLOR_GRAY2BGR);
    color.setTo(cv::Scalar(0,0,255), edges);
    return color;
}
}

void plotQ2_1(const std::string& dir, const cv::Mat1b& src, const Image& smooth,
              const edge::Gradient& grad, const edge::Result& four, const edge::Result& interp) {
    auto save = [&](const std::string& name, const cv::Mat& img) {
        if (!cv::imwrite(dir + name + ".png", img)) CV_Error(cv::Error::StsError, name);
    };
    double peak;
    cv::minMaxLoc(grad.magnitude, nullptr, &peak);
    double scale = peak > 0 ? 255 / peak : 0;
    cv::Mat1b blur, mag;
    smooth.convertTo(blur, CV_8U);
    grad.magnitude.convertTo(mag, CV_8U, scale);
    cv::Mat3b hsv(src.size()), direction;
    for (int y = 0; y < src.rows; ++y) {
        for (int x = 0; x < src.cols; ++x) {
            double a = grad.angle(y,x);
            if (a < 0) a += 2*CV_PI;
            int hue = cvRound(a * 90 / CV_PI) % 180;
            hsv(y,x) = cv::Vec3b(hue, 255, cv::saturate_cast<uchar>(mag(y,x)*3));
        }
    }
    cv::cvtColor(hsv, direction, cv::COLOR_HSV2BGR);
    save("01_smooth", blur);
    save("02_magnitude", mag);
    save("02_direction", direction);
    std::vector<cv::Mat> panels{src, blur, mag, direction};
    std::vector<std::string> titles{"Input", "1  Gaussian", "2  Gradient magnitude", "2  Direction (hue)"};
    auto add = [&](const edge::Result& r, std::string tag) {
        cv::Mat1b thin;
        r.nms.convertTo(thin, CV_8U, scale);
        cv::Mat3b color(src.size(), cv::Vec3b(0,0,0));
        color.setTo(cv::Scalar(0,0,255), r.labels == edge::Weak);
        color.setTo(cv::Scalar::all(255), r.labels == edge::Strong);
        save("03_nms_" + tag, thin);
        save("04_threshold_" + tag, color);
        save("05_edges_" + tag, r.edges);
        panels.insert(panels.end(), {thin, color, r.edges});
        titles.insert(titles.end(), {"3  NMS / " + tag, "4  Strong: white, weak: red / " + tag, "5  BFS / " + tag});
    };
    add(four, "four");
    add(interp, "interp");
    std::vector<cv::Mat> rows;
    std::vector<std::string> captions;
    for (int i : {0,1, 2,3, 4,7, 5,8, 6,9}) {
        rows.push_back(panels[i]);
        captions.push_back(titles[i]);
    }
    save("overview", grid(rows, captions, 2, {434,300}, cv::INTER_AREA));
    cv::Rect roi(298, 100, 112, 84);
    save("nms_zoom", grid({src(roi), panels[4](roi), panels[7](roi), mag(roi), four.edges(roi), interp.edges(roi)},
        {"Input (4x)", "NMS / four", "NMS / interpolated", "Magnitude", "BFS / four", "BFS / interpolated"},
        3, {448,336}, cv::INTER_NEAREST));
}

void plotQ2_2(const std::string& dir, const std::string& tag, const cv::Mat1b& src,
              const Image& logImg, const edge::CompareParams& params,
              const edge::CompareResult& r, const std::vector<cv::Rect>& rois) {
    (void)params;
    auto save = [&](const std::string& name, const cv::Mat& img) {
        if (!cv::imwrite(dir + name + ".png", img)) CV_Error(cv::Error::StsError, name);
    };
    save(tag + "_sobel", r.sobel);
    save(tag + "_log_no_gate", r.logNoGate);
    save(tag + "_log", r.logEdges);
    save(tag + "_canny_self", r.cannyFour);
    save(tag + "_canny_interp", r.cannyInterp);
    save(tag + "_canny_cv", r.cannyCv);
    save(tag + "_canny_cv_l1", r.cannyCvL1);
    save(tag + "_canny_cv_raw", r.cannyCvRaw);
    save(tag + "_self_u8_smooth", r.selfU8In);

    // 自实现与官方逐像素差异着色图：白=共同边缘，绿=仅自实现检出，红=仅官方检出
    auto diffMap = [](const cv::Mat1b& a, const cv::Mat1b& b) {
        cv::Mat3b out(a.size(), cv::Vec3b(0,0,0));
        cv::Mat1b both, onlyA, onlyB;
        cv::bitwise_and(a, b, both);
        cv::bitwise_and(a, ~b, onlyA);
        cv::bitwise_and(~a, b, onlyB);
        out.setTo(cv::Vec3b(255,255,255), both);
        out.setTo(cv::Vec3b(0,255,0), onlyA);
        out.setTo(cv::Vec3b(0,0,255), onlyB);
        return out;
    };
    cv::Mat3b diffFull = diffMap(r.cannyFour, r.cannyCv);
    cv::Mat3b diffBand(38, diffFull.cols, cv::Vec3b(28,25,22));
    cv::putText(diffBand, "White: both", {10,25}, cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255,255,255), 1, cv::LINE_AA);
    cv::putText(diffBand, "Green: self only", {220,25}, cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0,255,0), 1, cv::LINE_AA);
    cv::putText(diffBand, "Red: OpenCV only", {470,25}, cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0,0,255), 1, cv::LINE_AA);
    cv::Mat diffStack;
    cv::vconcat(diffBand, diffFull, diffStack);
    save(tag + "_diff_map", diffStack);

    // LoG 响应图：正值偏亮、负值偏暗、零值中灰（边缘正负交界即过零点所在位置）
    double maxAbs = 0;
    for (int y = 0; y < logImg.rows; ++y)
        for (int x = 0; x < logImg.cols; ++x) maxAbs = std::max(maxAbs, std::abs(logImg(y,x)));
    cv::Mat1b logGray;
    logImg.convertTo(logGray, CV_8U, maxAbs > 0 ? 127.0/maxAbs : 0, 127.0);
    save(tag + "_log_response", logGray);

    int tw = 420, th = int(std::lround(double(tw) * src.rows / src.cols));
    // 在原图上标出放大区域框，方便读者对应局部位置
    cv::Mat3b marked;
    cv::cvtColor(src, marked, cv::COLOR_GRAY2BGR);
    const cv::Scalar boxColors[] = {cv::Scalar(0,255,255), cv::Scalar(0,255,0), cv::Scalar(255,180,0)};
    for (int i = 0; i < int(rois.size()); ++i) {
        cv::rectangle(marked, rois[i], boxColors[i%3], 2);
        cv::putText(marked, "R" + std::to_string(i+1), {rois[i].x, std::max(14, rois[i].y-5)},
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, boxColors[i%3], 2, cv::LINE_AA);
    }
    save(tag + "_compare_all", grid(
        {marked, r.sobel, r.logEdges, r.cannyFour,
         r.logNoGate, r.cannyCv, r.cannyCvL1, r.cannyCvRaw},
        {"Input (R1/R2 marked)", "1 Sobel single threshold", "2 LoG + ZC (gated)", "3 Self Canny (four-dir)",
         "2 LoG + ZC (no gate)", "4 OpenCV Canny (L2, matched)", "CV Canny L1 norm (ablation)",
         "CV Canny raw input (no Gauss)"},
        4, {tw, th}, cv::INTER_AREA));

    std::vector<cv::Mat> diffTiles1, diffTiles2;
    for (int i = 0; i < int(rois.size()); ++i) {
        cv::Rect roi = rois[i];
        int s = std::max(2, std::min(5, 420 / roi.width));
        cv::Size zs(roi.width * s, roi.height * s);
        cv::Mat3b inColor, oSobel, oLog, oSelf, oCv, oCvRaw;
        cv::cvtColor(src(roi), inColor, cv::COLOR_GRAY2BGR);
        oSobel = overlay(src(roi), r.sobel(roi));
        oLog = overlay(src(roi), r.logEdges(roi));
        oSelf = overlay(src(roi), r.cannyFour(roi));
        oCv = overlay(src(roi), r.cannyCv(roi));
        oCvRaw = overlay(src(roi), r.cannyCvRaw(roi));
        save(tag + "_roi" + std::to_string(i+1), grid(
            {inColor, r.sobel(roi), r.logEdges(roi), r.cannyFour(roi), r.cannyCv(roi),
             oSobel, oLog, oSelf, oCv, oCvRaw},
            {"Input (nearest zoom)", "1 Sobel binary", "2 LoG ZC (gated)",
             "3 Self Canny (four)", "4 OpenCV Canny",
             "Overlay: 1 Sobel", "Overlay: 2 LoG", "Overlay: 3 Self Canny",
             "Overlay: 4 OpenCV", "Overlay: CV Canny raw (no Gauss)"},
            5, zs, cv::INTER_NEAREST));

        cv::Mat3b dFour = diffMap(r.cannyFour, r.cannyCv)(roi);
        cv::Mat3b dU8 = diffMap(r.selfU8In, r.cannyCv)(roi);
        cv::Mat3b dInterp = diffMap(r.cannyInterp, r.cannyCv)(roi);
        if (i == 0) diffTiles1 = {inColor, dFour, dU8, dInterp};
        else diffTiles2 = {inColor, dFour, dU8, dInterp};
    }
    if (!diffTiles1.empty() && !diffTiles2.empty()) {
        cv::Mat3b dFour = diffMap(r.cannyFour, r.cannyCv);
        cv::Mat3b dU8 = diffMap(r.selfU8In, r.cannyCv);
        cv::Mat3b dInterp = diffMap(r.cannyInterp, r.cannyCv);
        cv::Size zs(rois[0].width * 3, rois[0].height * 3);
        save(tag + "_diff_detail", grid(
            {diffTiles1[0], dFour(rois[0]), dU8(rois[0]), dInterp(rois[0]),
             diffTiles2[0], dFour(rois[1]), dU8(rois[1]), dInterp(rois[1])},
            {"R1 input", "R1 diff: self four vs CV", "R1 diff: self on u8 vs CV", "R1 diff: self interp vs CV",
             "R2 input", "R2 diff: self four vs CV", "R2 diff: self on u8 vs CV", "R2 diff: self interp vs CV"},
            4, zs, cv::INTER_NEAREST));
    }
}

namespace {
struct LabeledTile {
    cv::Mat img;
    std::string title, subtitle;
};

cv::Mat gridLabeled(const std::vector<LabeledTile>& tiles, int cols, cv::Size size, int interpolation) {
    int rowsCount = int(tiles.size()) / cols;
    int cw = size.width + 10, ch = size.height + 56;
    cv::Mat3b canvas(ch * rowsCount + 6, cw * cols + 6, cv::Vec3b(28,25,22));
    for (int i = 0; i < int(tiles.size()); ++i) {
        int x = i % cols * cw + 5, y = i / cols * ch + 3;
        cv::Mat t;
        cv::resize(tiles[i].img, t, size, 0, 0, interpolation);
        if (t.channels() == 1) cv::cvtColor(t, t, cv::COLOR_GRAY2BGR);
        t.copyTo(canvas(cv::Rect(x, y+44, size.width, size.height)));
        cv::rectangle(canvas, {x, y+44, size.width, size.height}, cv::Scalar(70,65,60), 1);
        cv::putText(canvas, tiles[i].title, {x+3, y+18}, cv::FONT_HERSHEY_SIMPLEX,
                    0.50, cv::Scalar(247,226,203), 1, cv::LINE_AA);
        cv::putText(canvas, tiles[i].subtitle, {x+3, y+36}, cv::FONT_HERSHEY_SIMPLEX,
                    0.46, cv::Scalar(180,225,180), 1, cv::LINE_AA);
    }
    return canvas;
}
}


namespace {
struct LineSeries {
    std::vector<double> xs, ys;
    cv::Scalar color;      // BGR
    bool squareMarker = false;
    std::string label;
};

// 通用二维折线图绘制：图例放在标题下方的独立区域，坐标轴和网格线清晰，不与数据线重叠
cv::Mat plotLines(const std::string& title, const std::string& xlabel, const std::string& ylabel,
                  const std::vector<LineSeries>& series, double ymin, double ymax, cv::Size canvasSize,
                  const std::vector<std::string>& xtickLabels = {}) {
    cv::Mat3b img(canvasSize.height, canvasSize.width, cv::Vec3b(255, 255, 255));
    int W = canvasSize.width, H = canvasSize.height;
    int nLegCols = series.size() <= 3 ? int(series.size()) : 3;
    int nLegRows = series.size() <= 3 ? 1 : 2;
    int top = nLegRows == 1 ? 96 : 122, bottom = H - 86, left = 84, right = W - 28;

    cv::putText(img, title, {left, 32}, cv::FONT_HERSHEY_SIMPLEX, 0.64, cv::Scalar(30,30,30), 2, cv::LINE_AA);
    cv::putText(img, ylabel, {6, top - 12}, cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(70,70,70), 1, cv::LINE_AA);

    double legW = double(W - 60) / std::max(1, nLegCols);
    for (size_t i = 0; i < series.size(); ++i) {
        int row = int(i) / nLegCols, col = int(i) % nLegCols;
        int lx = int(30 + col * legW), ly = 56 + row * 24;
        cv::line(img, {lx, ly}, {lx+22, ly}, series[i].color, 2, cv::LINE_AA);
        if (series[i].squareMarker) cv::rectangle(img, {lx+8, ly-3}, {lx+14, ly+3}, series[i].color, -1, cv::LINE_AA);
        else cv::circle(img, {lx+11, ly}, 3, series[i].color, -1, cv::LINE_AA);
        cv::putText(img, series[i].label, {lx+28, ly+5}, cv::FONT_HERSHEY_SIMPLEX, 0.44, cv::Scalar(40,40,40), 1, cv::LINE_AA);
    }

    double x0 = 1e100, x1 = -1e100;
    for (const auto& s : series)
        for (double x : s.xs) { x0 = std::min(x0, x); x1 = std::max(x1, x); }
    double padX = (x1 - x0) * 0.06;
    double xmin = x0 - padX, xmax = x1 + padX;
    auto mapX = [&](double x) { return int(std::lround(left + (x - xmin) / (xmax - xmin) * (right - left))); };
    auto mapY = [&](double y) {
        double yy = std::max(ymin, std::min(ymax, y));
        return int(std::lround(bottom - (yy - ymin) / (ymax - ymin) * (bottom - top)));
    };

    for (int i = 0; i <= 5; ++i) {
        double yv = ymin + (ymax - ymin) * i / 5.0;
        int yy = mapY(yv);
        cv::line(img, {left, yy}, {right, yy}, cv::Scalar(232,232,232), 1, cv::LINE_AA);
        char buf[32];
        std::snprintf(buf, sizeof(buf), ymax >= 100 ? "%.0f" : "%.2f", yv);
        cv::putText(img, buf, {left - 64, yy + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(80,80,80), 1, cv::LINE_AA);
    }
    if (!xtickLabels.empty()) {
        for (size_t i = 0; i < xtickLabels.size(); ++i) {
            double xv = x0 + (x1 - x0) * i / std::max<size_t>(1, xtickLabels.size() - 1);
            int xx = mapX(xv);
            cv::line(img, {xx, top}, {xx, bottom}, cv::Scalar(236,236,236), 1, cv::LINE_AA);
            cv::putText(img, xtickLabels[i], {xx - 24, bottom + 24}, cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(60,60,60), 1, cv::LINE_AA);
        }
    } else {
        for (double xv : series[0].xs) {
            int xx = mapX(xv);
            cv::line(img, {xx, top}, {xx, bottom}, cv::Scalar(236,236,236), 1, cv::LINE_AA);
            char buf[24];
            std::snprintf(buf, sizeof(buf), "%.1f", xv);
            cv::putText(img, buf, {xx - 12, bottom + 24}, cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(60,60,60), 1, cv::LINE_AA);
        }
    }
    cv::line(img, {left, top}, {left, bottom}, cv::Scalar(50,50,50), 1, cv::LINE_AA);
    cv::line(img, {left, bottom}, {right, bottom}, cv::Scalar(50,50,50), 1, cv::LINE_AA);

    for (const auto& s : series) {
        for (size_t i = 1; i < s.xs.size(); ++i)
            cv::line(img, {mapX(s.xs[i-1]), mapY(s.ys[i-1])}, {mapX(s.xs[i]), mapY(s.ys[i])}, s.color, 2, cv::LINE_AA);
        for (size_t i = 0; i < s.xs.size(); ++i) {
            cv::Point c(mapX(s.xs[i]), mapY(s.ys[i]));
            if (s.squareMarker) {
                cv::rectangle(img, {c.x-4, c.y-4}, {c.x+4, c.y+4}, s.color, -1, cv::LINE_AA);
                cv::rectangle(img, {c.x-4, c.y-4}, {c.x+4, c.y+4}, cv::Scalar(255,255,255), 1, cv::LINE_AA);
            } else {
                cv::circle(img, c, 4, s.color, -1, cv::LINE_AA);
            }
        }
    }
    cv::Size tsz = cv::getTextSize(xlabel, cv::FONT_HERSHEY_SIMPLEX, 0.50, 1, nullptr);
    cv::putText(img, xlabel, {(W - tsz.width)/2, H - 20}, cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(50,50,50), 1, cv::LINE_AA);
    return img;
}
}

void plotQ2_3(const std::string& dir, const cv::Mat1b& cleanSrc, const cv::Mat1b& cleanRef,
              const cv::Mat1b& src15, const std::vector<SigmaTrial>& s15,
              const cv::Mat1b& src30, const std::vector<SigmaTrial>& s30,
              const std::vector<StrategyTrial>& t15, const std::vector<StrategyTrial>& t30) {
    auto save = [&](const std::string& name, const cv::Mat& img) {
        if (!cv::imwrite(dir + name + ".png", img)) CV_Error(cv::Error::StsError, name);
    };
    // 1. 输入与无噪基准总览
    save("clean_ref_edges", cleanRef);
    save("inputs_and_clean_ref", grid(
        {cleanSrc, cleanRef, src15, src30},
        {"Clean input building.png", "Clean Canny reference (sigma=1.0, 50/100)",
         "Noise input sigma_n=15", "Noise input sigma_n=30"},
        2, {434,300}, cv::INTER_AREA));

    // 2. 平滑尺度 sigma 网格对比（固定 50/100）
    auto makeSigmaGrid = [&](const std::vector<SigmaTrial>& trials, const std::string& name) {
        std::vector<LabeledTile> tiles;
        for (const SigmaTrial& t : trials) {
            char title[64], sub[96];
            std::snprintf(title, sizeof(title), "sigma=%.1f  K=%d  (50/100)", t.sigma, t.k);
            std::snprintf(sub, sizeof(sub), "IoU=%.3f  edges=%d  off=%.2fpx", t.iou, t.edgePixels, t.meanOffset);
            tiles.push_back({t.edges, title, sub});
        }
        save(name, gridLabeled(tiles, 3, {420, 290}, cv::INTER_AREA));
    };
    makeSigmaGrid(s15, "s15_sigma_grid");
    makeSigmaGrid(s30, "s30_sigma_grid");

    // 3. 双阈值滞后连接 vs 两种单阈值（每行一种策略，每列一组 1:2 阈值，逐格标注 IoU / FP / FN）
    auto makeThGrid = [&](const std::vector<StrategyTrial>& trials, const std::string& name) {
        std::vector<LabeledTile> tiles;
        auto pushRow = [&](const std::string& strategy, int kind) {
            for (const StrategyTrial& t : trials) {
                char title[80], sub[96];
                double iou = kind == 0 ? t.iouStrong : (kind == 1 ? t.iouLow : t.iouBfs);
                int fp = kind == 0 ? t.fpStrong : (kind == 1 ? t.fpLow : t.fpBfs);
                int fn = kind == 0 ? t.fnStrong : (kind == 1 ? t.fnLow : t.fnBfs);
                std::snprintf(title, sizeof(title), "%s [%.0f/%.0f]", strategy.c_str(), t.low, t.high);
                std::snprintf(sub, sizeof(sub), "IoU=%.3f FP=%d FN=%d", iou, fp, fn);
                cv::Mat1b m = kind == 0 ? t.strongOnly : (kind == 1 ? t.lowOnly : t.bfs);
                tiles.push_back({m, title, sub});
            }
        };
        pushRow("Strong only", 0);
        pushRow("Low-threshold only", 1);
        pushRow("Double + BFS", 2);
        save(name, gridLabeled(tiles, int(trials.size()), {330, 228}, cv::INTER_AREA));
    };
    makeThGrid(t15, "s15_threshold_grid");
    makeThGrid(t30, "s30_threshold_grid");

    // 4. 纯 C++ 绘制四张统计曲线图（数据直接来自本次实验内存中的统计量，无需 Python）
    std::vector<double> xs15;
    for (const auto& t : s15) xs15.push_back(t.sigma);
    std::vector<std::string> thLabels;
    for (const auto& t : t15) {
        char b[24];
        std::snprintf(b, sizeof(b), "%.0f/%.0f", t.low, t.high);
        thLabels.push_back(b);
    }
    std::vector<double> thXs;
    for (size_t i = 0; i < thLabels.size(); ++i) thXs.push_back(double(i));

    auto curve1 = plotLines("Self Canny on noisy building (fixed TL/TH = 50/100)",
                            "Gaussian smoothing sigma", "IoU vs clean reference",
                            {{xs15, [&]{std::vector<double> v; for(auto& t:s15) v.push_back(t.iou); return v;}(), {205,95,35}, false, "noise sigma_n=15"},
                             {xs15, [&]{std::vector<double> v; for(auto& t:s30) v.push_back(t.iou); return v;}(), {40,40,210}, true, "noise sigma_n=30"}},
                            0.0, 0.68, {920, 540});
    save("curve_sigma_iou", curve1);

    auto p21 = plotLines("False positives (FP) and missed edges (FN) vs sigma",
                         "Gaussian smoothing sigma", "Pixel count",
                         {{xs15, [&]{std::vector<double> v; for(auto& t:s15) v.push_back(t.fp); return v;}(), {205,95,35}, false, "s15 FP"},
                          {xs15, [&]{std::vector<double> v; for(auto& t:s15) v.push_back(t.fn); return v;}(), {205,95,35}, true, "s15 FN"},
                          {xs15, [&]{std::vector<double> v; for(auto& t:s30) v.push_back(t.fp); return v;}(), {40,40,210}, false, "s30 FP"},
                          {xs15, [&]{std::vector<double> v; for(auto& t:s30) v.push_back(t.fn); return v;}(), {40,40,210}, true, "s30 FN"}},
                         0.0, 115000.0, {820, 540});
    auto p22 = plotLines("Mean localization offset of matched edges",
                         "Gaussian smoothing sigma", "Mean offset (pixels)",
                         {{xs15, [&]{std::vector<double> v; for(auto& t:s15) v.push_back(t.meanOffset); return v;}(), {205,95,35}, false, "s15 mean offset"},
                          {xs15, [&]{std::vector<double> v; for(auto& t:s30) v.push_back(t.meanOffset); return v;}(), {40,40,210}, true, "s30 mean offset"}},
                         0.0, 1.8, {820, 540});
    cv::Mat curve2;
    cv::hconcat(std::vector<cv::Mat>{p21, p22}, curve2);
    save("curve_sigma_tradeoff", curve2);

    auto makeIoUPanel = [&](const std::vector<StrategyTrial>& tv, const std::string& tag) {
        std::vector<double> vs, vl, vb;
        for (const auto& t : tv) { vs.push_back(t.iouStrong); vl.push_back(t.iouLow); vb.push_back(t.iouBfs); }
        return plotLines("Threshold strategies IoU - noise " + tag,
                         "Threshold pair (TL/TH), ratio 1:2", "IoU vs clean reference",
                         {{thXs, vs, {130,130,130}, true, "Strong only (M>=TH)"},
                          {thXs, vl, {30,140,230}, false, "Low threshold only (M>=TL)"},
                          {thXs, vb, {205,95,35}, true, "Double threshold + BFS"}},
                         0.15, 0.62, {820, 540}, thLabels);
    };
    cv::Mat curve3;
    cv::hconcat(std::vector<cv::Mat>{makeIoUPanel(t15, "s15 (fixed sigma=1.5)"),
                                    makeIoUPanel(t30, "s30 (fixed sigma=1.5)")}, curve3);
    save("curve_threshold_iou", curve3);

    auto makeFpFnPanel = [&](const std::vector<StrategyTrial>& tv, const std::string& tag, double ymax) {
        std::vector<double> sfp, sfn, lfp, lfn, bfp, bfn;
        for (const auto& t : tv) {
            sfp.push_back(t.fpStrong); sfn.push_back(t.fnStrong);
            lfp.push_back(t.fpLow); lfn.push_back(t.fnLow);
            bfp.push_back(t.fpBfs); bfn.push_back(t.fnBfs);
        }
        return plotLines("FP (circle) and FN (square) - noise " + tag,
                         "Threshold pair (TL/TH), ratio 1:2", "Pixel count",
                         {{thXs, sfp, {130,130,130}, false, "Strong FP"},
                          {thXs, sfn, {130,130,130}, true, "Strong FN"},
                          {thXs, lfp, {30,140,230}, false, "Low FP"},
                          {thXs, lfn, {30,140,230}, true, "Low FN"},
                          {thXs, bfp, {205,95,35}, false, "BFS FP"},
                          {thXs, bfn, {205,95,35}, true, "BFS FN"}},
                         0.0, ymax, {880, 560}, thLabels);
    };
    cv::Mat curve4;
    cv::hconcat(std::vector<cv::Mat>{makeFpFnPanel(t15, "s15", 55000.0),
                                    makeFpFnPanel(t30, "s30", 100000.0)}, curve4);
    save("curve_threshold_fp_fn", curve4);
}
