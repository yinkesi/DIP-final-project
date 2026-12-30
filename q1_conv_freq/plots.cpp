#include "plots.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>

using namespace cv;
using std::string;
const Scalar ink(53, 43, 30), blue(173, 91, 25), orange(25, 101, 200);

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

static void chart(Mat& canvas, const Result& r, int x, int y, bool ratio, double top) {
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

void plot(const Image& src, const std::vector<Result>& data) {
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
    CV_Assert(imwrite(folder+"gaussian.png", blur));
    CV_Assert(imwrite(folder+"sobel.png", sobel));
    CV_Assert(imwrite(folder+"border.png", border));
    CV_Assert(imwrite(folder+"timing.png", time));
}

