#include "plot_q1.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace cv;
using std::string;

// ==================== 1.1 排版函数（内部使用） ====================

static const Scalar ink(53, 43, 30), blue(173, 91, 25), orange(25, 101, 200);

static void label(Mat& canvas, string text, int x, int y, Scalar color = ink) {
    putText(canvas, text, {x,y}, FONT_HERSHEY_SIMPLEX, .65, color, 1, LINE_AA);
}

static void tile(Mat& canvas, const Image& im, int col, int row, string title,
                 double scale = 1, double offset = 0) {
    int x = 16 + 528*col, y = 48 + 560*row;
    label(canvas, title, x, y-15);
    Mat gray, big;
    im.convertTo(gray, CV_8U, scale, offset);
    resize(gray, big, {512,512}, 0, 0, INTER_NEAREST);
    cvtColor(big, canvas(Rect(x,y,512,512)), COLOR_GRAY2BGR);
}

static void chart(Mat& canvas, const ConvResult& r, int x, int y, bool ratio, double top) {
    label(canvas, r.mode + (ratio ? "  /  Speedup (x)" : "  /  Mean time (ms)"), x, y-56);
    label(canvas, ratio ? "Measured" : "Direct", x, y-23, blue);
    label(canvas, ratio ? "Theory K/2" : "Separable", x+180, y-23, orange);
    for (int i = 0; i <= 4; ++i) {
        int yy = y+260-65*i;
        line(canvas, {x,yy}, {x+550,yy}, Scalar::all(225));
        label(canvas, format("%.0f", top*i/4), x-54, yy+6);
    }
    int sizes[] = {5,15,31};
    for (int i = 0; i < 3; ++i) {
        int cx = x+95+180*i;
        label(canvas, "K="+std::to_string(sizes[i]), cx-24, y+290);
        double d = r.directMs[i], s = r.sepMs[i];
        for (int j = 0; j < 2; ++j) {
            double value = ratio ? (j ? sizes[i]/2.0 : d/s) : (j ? s : d);
            int bx = cx-72+76*j, by = y+260-cvRound(value/top*260);
            Scalar color = j ? orange : blue;
            rectangle(canvas, {bx,by}, {bx+64,y+260}, color, FILLED);
            label(canvas, format("%.2f", value), bx-3, by-6, color);
        }
    }
}

void plotQ1_1(const Image& src, const std::vector<ConvResult>& data, const string& outDir) {
    Mat blur(1136,1600,CV_8UC3,Scalar::all(255)), sobel = blur.clone();
    Mat border(576,1600,CV_8UC3,Scalar::all(255)), time(830,1400,CV_8UC3,Scalar::all(255));
    Rect crop(0,0,100,100);
    tile(border, src(crop), 0, 0, "Original");
    double peak = 0, mag = 0, speed = 15.5, ms = 0;
    for (const auto& r : data) {
        peak = std::max({peak, norm(r.gx,NORM_INF), norm(r.gy,NORM_INF)});
        mag = std::max(mag, norm(r.mag,NORM_INF));
        for (int i = 0; i < 3; ++i) {
            ms = std::max({ms,r.directMs[i],r.sepMs[i]});
            speed = std::max(speed, r.directMs[i]/r.sepMs[i]);
        }
    }
    for (int i = 0; i < 2; ++i) {
        const auto& r = data[i];
        string names[] = {"5","15","31"};
        for (int j = 0; j < 3; ++j)
            tile(blur, r.blur[j], j, i, r.mode+" | K="+names[j]);
        tile(border, r.blur[2](crop), i+1, 0, r.mode+" | K=31");
        tile(sobel, r.gx, 0, i, r.mode+" | Gx", 127.5/peak, 127.5);
        tile(sobel, r.gy, 1, i, r.mode+" | Gy", 127.5/peak, 127.5);
        tile(sobel, r.mag, 2, i, r.mode+" | Magnitude", 255/mag);
        chart(time, r, 85+i*690, 90, false, std::ceil(ms/40)*40);
        chart(time, r, 85+i*690, 505, true, std::ceil(speed/4)*4);
    }
    CV_Assert(imwrite(outDir+"gaussian.png", blur));
    CV_Assert(imwrite(outDir+"sobel.png", sobel));
    CV_Assert(imwrite(outDir+"border.png", border));
    CV_Assert(imwrite(outDir+"timing.png", time));
}

// ==================== 1.2 排版函数（内部使用） ====================

static void labelFit(Mat& canvas, const string& text, int x, int baselineY, int maxWidth) {
    double scale = 0.5;
    int baseline = 0;
    Size sz = getTextSize(text, FONT_HERSHEY_SIMPLEX, scale, 1, &baseline);
    while (sz.width > maxWidth && scale > 0.3) {
        scale -= 0.02;
        sz = getTextSize(text, FONT_HERSHEY_SIMPLEX, scale, 1, &baseline);
    }
    putText(canvas, text, {x, baselineY}, FONT_HERSHEY_SIMPLEX, scale, Scalar(40, 40, 40), 1, LINE_AA);
}

static void label256(Mat& canvas, const string& text, int x, int baselineY) {
    labelFit(canvas, text, x, baselineY, 256);
}

static void paste256(Mat& canvas, const Mat& u8, int col, int row,
                     const string& line1, const string& line2 = "") {
    int x = 16 + col * 276;
    int top = 10 + row * 322;
    label256(canvas, line1, x, top + 14);
    if (!line2.empty()) label256(canvas, line2, x, top + 32);
    Rect roi(x, top + 42, 256, 256);
    if (u8.type() == CV_8UC1) cvtColor(u8, canvas(roi), COLOR_GRAY2BGR);
    else u8.copyTo(canvas(roi));
}

static Mat toU8(const freq::ReconResult& r) {
    return freq::minMaxToU8(r.image, r.minVal, r.maxVal);
}

static string rangeText(const freq::ReconResult& r) {
    return format("range [%.4f, %.4f]", r.minVal, r.maxVal);
}

void plotQ1_2(const string& outDir, const ImageFreqResult& lena, const ImageFreqResult& caman,
              const freq::ReconResult& swapLC, const freq::ReconResult& swapCL) {
    CV_Assert(imwrite(outDir + lena.fileTag + "_log_mag.png", lena.logMag8));
    CV_Assert(imwrite(outDir + lena.fileTag + "_phase.png", lena.phase8));
    CV_Assert(imwrite(outDir + caman.fileTag + "_log_mag.png", caman.logMag8));
    CV_Assert(imwrite(outDir + caman.fileTag + "_phase.png", caman.phase8));

    Mat spectra(640, 840, CV_8UC3, Scalar::all(255));
    paste256(spectra, lena.orig8, 0, 0, lena.name + " Original");
    paste256(spectra, lena.logMag8, 1, 0, lena.name + " Log-Magnitude (centered)");
    paste256(spectra, lena.phase8, 2, 0, lena.name + " Phase (-pi..pi)");
    paste256(spectra, caman.orig8, 0, 1, caman.name + " Original");
    paste256(spectra, caman.logMag8, 1, 1, caman.name + " Log-Magnitude");
    paste256(spectra, caman.phase8, 2, 1, caman.name + " Phase (-pi..pi)");
    CV_Assert(imwrite(outDir + "dft_spectra.png", spectra));

    Mat reconA(640, 564, CV_8UC3, Scalar::all(255));
    paste256(reconA, lena.orig8, 0, 0, lena.name + " Original");
    paste256(reconA, toU8(lena.full), 1, 0, "(a) Full Recon: " + lena.name,
             format("max abs err = %.3e", lena.fullMaxErr));
    paste256(reconA, caman.orig8, 0, 1, caman.name + " Original");
    paste256(reconA, toU8(caman.full), 1, 1, "(a) Full Recon: " + caman.name,
             format("max abs err = %.3e", caman.fullMaxErr));
    CV_Assert(imwrite(outDir + "full_recon.png", reconA));

    double bP99L = lena.magOnlyDispMax;
    double bP99C = caman.magOnlyDispMax;

    Mat bcFig(640, 840, CV_8UC3, Scalar::all(255));
    paste256(bcFig, lena.orig8, 0, 0, lena.name + " Original");
    paste256(bcFig, freq::minMaxToU8(lena.magOnly.image, lena.magOnly.minVal, bP99L), 1, 0,
             "(b) Magnitude Only: " + lena.name,
             format("P99 disp [%.4f, %.4f]", lena.magOnly.minVal, bP99L));
    paste256(bcFig, toU8(lena.phaseOnly), 2, 0, "(c) Phase Only: " + lena.name, rangeText(lena.phaseOnly));
    paste256(bcFig, caman.orig8, 0, 1, caman.name + " Original");
    paste256(bcFig, freq::minMaxToU8(caman.magOnly.image, caman.magOnly.minVal, bP99C), 1, 1,
             "(b) Magnitude Only: " + caman.name,
             format("P99 disp [%.4f, %.4f]", caman.magOnly.minVal, bP99C));
    paste256(bcFig, toU8(caman.phaseOnly), 2, 1, "(c) Phase Only: " + caman.name, rangeText(caman.phaseOnly));
    CV_Assert(imwrite(outDir + "amp_phase_only.png", bcFig));

    Mat bCompare(640, 564, CV_8UC3, Scalar::all(255));
    paste256(bCompare, toU8(lena.magOnly), 0, 0, lena.name + " (b) Strict Min-Max", rangeText(lena.magOnly));
    paste256(bCompare, freq::minMaxToU8(lena.magOnly.image, lena.magOnly.minVal, bP99L), 1, 0,
             lena.name + " (b) P99 Clipped", format("disp [%.4f, %.4f]", lena.magOnly.minVal, bP99L));
    paste256(bCompare, toU8(caman.magOnly), 0, 1, caman.name + " (b) Strict Min-Max", rangeText(caman.magOnly));
    paste256(bCompare, freq::minMaxToU8(caman.magOnly.image, caman.magOnly.minVal, bP99C), 1, 1,
             caman.name + " (b) P99 Clipped", format("disp [%.4f, %.4f]", caman.magOnly.minVal, bP99C));
    CV_Assert(imwrite(outDir + "b_display_compare.png", bCompare));

    Mat swapFig(640, 564, CV_8UC3, Scalar::all(255));
    paste256(swapFig, toU8(lena.full), 0, 0, "Amp: Lena | Phase: Lena", rangeText(lena.full));
    paste256(swapFig, toU8(swapLC), 1, 0, "Amp: Lena | Phase: Cameraman", rangeText(swapLC));
    paste256(swapFig, toU8(swapCL), 0, 1, "Amp: Cameraman | Phase: Lena", rangeText(swapCL));
    paste256(swapFig, toU8(caman.full), 1, 1, "Amp: Cameraman | Phase: Cameraman", rangeText(caman.full));
    CV_Assert(imwrite(outDir + "mag_phase_swap.png", swapFig));
}

// 把差值绝对值矩阵按自身最大值映射到 0~255，并通过引用参数返回真实最大绝对误差
static Mat diffMap(const Image& a, const Image& b, double& maxAbs) {
    Image d;
    absdiff(a, b, d);
    double minVal = 0.0;
    minMaxLoc(d, &minVal, &maxAbs);
    Mat scaled, u8;
    scaled = d * (maxAbs > 0.0 ? 255.0 / maxAbs : 0.0);
    scaled.convertTo(u8, CV_8U);
    return u8;
}

static void paste512(Mat& canvas, const Mat& u8, int col, int row, const string& l1, const string& l2 = "") {
    int x = 16 + col * 532;
    int top = 10 + row * 588;
    labelFit(canvas, l1, x, top + 16, 512);
    if (!l2.empty()) labelFit(canvas, l2, x, top + 36, 512);
    Rect roi(x, top + 46, 512, 512);
    if (u8.type() == CV_8UC1) cvtColor(u8, canvas(roi), COLOR_GRAY2BGR);
    else u8.copyTo(canvas(roi));
}

static Mat toGray8(const Image& im) {
    Mat u8;
    im.convertTo(u8, CV_8U);
    return u8;
}

static const Scalar colDirect(180, 80, 20), colSep(30, 130, 220), colFreq(50, 160, 50);

// 绘制单幅 "耗时随核尺寸 K 变化" 折线面板：drawDirect 为 false 时不画直接卷积，用于局部放大观察可分离与频域
static void drawTimePanel(Mat& canvas, const string& title, const string& subtitle,
                          const std::vector<double>& ks, const std::vector<double>& direct,
                          const std::vector<double>& sep, const std::vector<double>& freq,
                          double yMax, int ox, int oy, bool drawDirect) {
    putText(canvas, title, {ox + 20, oy + 26}, FONT_HERSHEY_SIMPLEX, 0.68, Scalar(30, 30, 30), 1, LINE_AA);
    putText(canvas, subtitle, {ox + 20, oy + 48}, FONT_HERSHEY_SIMPLEX, 0.48, Scalar(90, 90, 90), 1, LINE_AA);

    int L = ox + 80, R = ox + 700, T = oy + 85, B = oy + 405;
    auto mapX = [&](double k) { return L + cvRound(k / 35.0 * (R - L)); };

    for (int g = 0; g <= 5; ++g) {
        int yy = B - cvRound((B - T) * g / 5.0);
        Scalar lc = (g == 0) ? Scalar(120, 120, 120) : Scalar(228, 228, 228);
        line(canvas, {L, yy}, {R, yy}, lc, 1, LINE_AA);
        string t = format("%.0f", yMax * g / 5.0);
        putText(canvas, t, {L - 55, yy + 5}, FONT_HERSHEY_SIMPLEX, 0.45, Scalar(80, 80, 80), 1, LINE_AA);
    }
    for (int k = 5; k <= 30; k += 5) {
        int xx = mapX(k);
        line(canvas, {xx, T}, {xx, B}, Scalar(235, 235, 235), 1, LINE_AA);
        putText(canvas, format("%d", k), {xx - 8, B + 20}, FONT_HERSHEY_SIMPLEX, 0.45, Scalar(80, 80, 80), 1, LINE_AA);
    }
    line(canvas, {L, T}, {L, B}, Scalar(120, 120, 120), 1, LINE_AA);
    putText(canvas, "Kernel size K", {L + 265, B + 44}, FONT_HERSHEY_SIMPLEX, 0.5, Scalar(60, 60, 60), 1, LINE_AA);
    putText(canvas, "Mean time (ms)", {L - 50, T - 10}, FONT_HERSHEY_SIMPLEX, 0.45, Scalar(80, 80, 80), 1, LINE_AA);

    int legY = oy + 72;
    struct Leg { string name; Scalar c; bool on; int x; } legs[3] = {
        {"Direct 2D", colDirect, drawDirect, L + 170},
        {"Separable", colSep, true, L + 315},
        {"Freq FFT", colFreq, true, L + 440}
    };
    for (const auto& lg : legs) {
        Scalar c = lg.on ? lg.c : Scalar(170, 170, 170);
        line(canvas, {lg.x, legY - 4}, {lg.x + 24, legY - 4}, c, 2, LINE_AA);
        string txt = lg.on ? lg.name : lg.name + " (off)";
        putText(canvas, txt, {lg.x + 30, legY}, FONT_HERSHEY_SIMPLEX, 0.43, c, 1, LINE_AA);
    }

    auto plotSeries = [&](const std::vector<double>& vals, const Scalar& col, int dx, int dy) {
        std::vector<Point> pts;
        for (size_t i = 0; i < ks.size(); ++i) {
            int px = mapX(ks[i]);
            int py = B - 30 - cvRound(std::min(vals[i], yMax) / yMax * (B - T - 34));
            pts.push_back({px, py});
        }
        for (size_t i = 1; i < pts.size(); ++i) line(canvas, pts[i - 1], pts[i], col, 2, LINE_AA);
        for (size_t i = 0; i < pts.size(); ++i) {
            circle(canvas, pts[i], 4, col, FILLED, LINE_AA);
            putText(canvas, format("%.1f", vals[i]), {pts[i].x + dx, pts[i].y + dy},
                    FONT_HERSHEY_SIMPLEX, 0.46, col, 1, LINE_AA);
        }
    };

    if (drawDirect) {
        plotSeries(direct, colDirect, -52, 5);
        plotSeries(freq, colFreq, -16, -12);
        plotSeries(sep, colSep, -16, 22);
    } else {
        plotSeries(freq, colFreq, -16, -12);
        plotSeries(sep, colSep, -16, 22);
    }
}

void plotQ1ConvCompare(const string& outDir, const Image& src, double sigma31,
                       const ConvTriple& zero31, const ConvTriple& rep31,
                       const std::vector<ConvCompareRow>& rows) {
    // 1) 等价性对比与误差分布图：结果图原尺寸 512 贴图，差值图按各自最大值线性拉伸显示
    Mat equiv(1172, 2140, CV_8UC3, Scalar::all(255));
    paste512(equiv, toGray8(src), 0, 0, "Original lena_512",
             format("K=31 Gaussian, sigma=%.4f (below)", sigma31));
    paste512(equiv, toGray8(zero31.direct), 1, 0, "Direct 2D | Zero border", "K=31 Gaussian blur");
    paste512(equiv, toGray8(zero31.sep), 2, 0, "Separable | Zero border", "K=31 Gaussian blur");
    paste512(equiv, toGray8(zero31.freq), 3, 0, "Freq FFT (DFT product)", "K=31 Gaussian blur");

    double mZS, mZF, mRS, mRF;
    Mat dZS = diffMap(zero31.direct, zero31.sep, mZS);
    Mat dZF = diffMap(zero31.direct, zero31.freq, mZF);
    Mat dRS = diffMap(rep31.direct, rep31.sep, mRS);
    Mat dRF = diffMap(rep31.direct, rep31.freq, mRF);
    paste512(equiv, dZS, 0, 1, "Zero |Direct - Sep| diff",
             format("max=%.3e, own min-max disp", mZS));
    paste512(equiv, dZF, 1, 1, "Zero |Direct - Freq| diff",
             format("max=%.3e, own min-max disp", mZF));
    paste512(equiv, dRS, 2, 1, "Replicate |Direct - Sep| diff",
             format("max=%.3e, own min-max disp", mRS));
    paste512(equiv, dRF, 3, 1, "Replicate |Direct - Freq| diff",
             format("max=%.3e, own min-max disp", mRF));
    CV_Assert(imwrite(outDir + "equiv_check.png", equiv));

    // 2) 耗时随 K 变化曲线：上排全量程三种方法，下排局部放大可分离与频域
    std::vector<double> ks{5, 15, 31};
    std::vector<double> zD, zS, zF, rD, rS, rF;
    for (const auto& r : rows) {
        if (r.borderName == "Zero") { zD.push_back(r.directMs); zS.push_back(r.sepMs); zF.push_back(r.freqMs); }
        else { rD.push_back(r.directMs); rS.push_back(r.sepMs); rF.push_back(r.freqMs); }
    }
    CV_Assert(zD.size() == 3 && rD.size() == 3);

    auto niceMax = [](double v, double step) { return std::ceil(v / step) * step; };
    double zFullMax = niceMax(std::max({zD[2], rD[2]}) * 1.12, 50.0);
    double zZoomMaxL = niceMax(std::max(*std::max_element(zS.begin(), zS.end()),
                                        *std::max_element(zF.begin(), zF.end())) * 1.25, 5.0);
    double zZoomMaxR = niceMax(std::max(*std::max_element(rS.begin(), rS.end()),
                                        *std::max_element(rF.begin(), rF.end())) * 1.25, 5.0);

    Mat tim(1050, 1560, CV_8UC3, Scalar::all(255));
    drawTimePanel(tim, "Zero border - All methods",
                  format("lena_512, 8-run mean, y: 0 ~ %.0f ms", zFullMax),
                  ks, zD, zS, zF, zFullMax, 20, 20, true);
    drawTimePanel(tim, "Replicate border - All methods",
                  format("lena_512, 8-run mean, y: 0 ~ %.0f ms", zFullMax),
                  ks, rD, rS, rF, zFullMax, 790, 20, true);
    drawTimePanel(tim, "Zero border - Zoom (Sep vs Freq)",
                  format("Direct 2D exceeds scale; y: 0 ~ %.0f ms", zZoomMaxL),
                  ks, zD, zS, zF, zZoomMaxL, 20, 530, false);
    drawTimePanel(tim, "Replicate border - Zoom (Sep vs Freq)",
                  format("Direct 2D exceeds scale; y: 0 ~ %.0f ms", zZoomMaxR),
                  ks, rD, rS, rF, zZoomMaxR, 790, 530, false);
    CV_Assert(imwrite(outDir + "timing_curves.png", tim));
}
