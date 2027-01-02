#include "core/convolution.h"
#include "core/fourier.h"
#include "plot_q1.h"
#include <opencv2/core.hpp>
#include <opencv2/core/utils/filesystem.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace cv;
using std::string;
using std::cerr;
using std::cout;
using std::endl;
using std::ofstream;
using std::setprecision;

const string folder = "results/q1_1/";
const string folder2 = "results/q1_2/";

using Clock = std::chrono::steady_clock; // 单调递增时钟，不受系统改时间影响
constexpr int repeats = 8;               // 每组计时轮数

// 三个实验子流程的前向声明（实现在本文件下方），供 main 分发调用
int runQ1_1();
int runQ1_2();
int runQ1ConvCompare();

// 程序唯一入口：根据命令行第一个参数决定跑哪一小题；不传参数默认全部依次运行
// 返回 0 代表正常结束，返回非 0 代表运行出错
int main(int argc, char** argv) {
    string which = argc > 1 ? argv[1] : "all"; // argc 为参数个数，argv[1] 为第一个参数字符串
    if (which == "q1_1") return runQ1_1();
    if (which == "q1_2") return runQ1_2();
    if (which == "conv_fft") return runQ1ConvCompare();
    if (which == "all") {
        if (int r = runQ1_1()) return r; // 先跑 1.1，若返回非 0（失败）立即退出，不再往下跑
        if (int r = runQ1_2()) return r; // 接着跑 1.2，失败同样退出
        return runQ1ConvCompare();       // 最后跑三种卷积对比，把它的返回值作为程序结果
    }
    cerr << "Usage: " << argv[0] << " [all|q1_1|q1_2|conv_fft]\n";
    return 1;
}

// 1.1 实验流程：读 lena_512 -> 两种边界下分别做高斯与 Sobel 卷积 -> 误差核对与计时 -> 写 CSV 并调绘图
int runQ1_1() {
    // 1) 读取图像并校验尺寸与通道类型，转为双精度浮点用于精确算误差
    Mat input = imread("data/q1/lena_512.png", cv::IMREAD_UNCHANGED);
    if (input.size() != Size(512, 512) || input.type() != CV_8UC1) {
        cerr << "Run from the project root with the original lena_512.png.\n";
        return 1;
    }
    cv::utils::fs::createDirectories(folder);
    Image src;
    input.convertTo(src, CV_64F);
    ofstream raw(folder + "runs.csv"), summary(folder + "summary.csv");
    CV_Assert(raw && summary);
    raw << "mode,kernel,trial,direct_ms,separable_ms\n" << setprecision(12);
    summary << "mode,kernel,max_abs,rmse,direct_ms,separable_ms,speedup,theory\n"
            << setprecision(15);

    const Kernel smooth = {1, 2, 1};   // Sobel 平滑方向一维向量
    const Kernel diff = {1, 0, -1};    // Sobel 差分方向一维向量
    std::vector<ConvResult> data;
    // 2) 外层遍历两种边界模式（补零、边缘复制）
    for (int border : {cv::BORDER_CONSTANT, cv::BORDER_REPLICATE}) {
        ConvResult result;
        result.mode = border == cv::BORDER_CONSTANT ? "Zero" : "Replicate";
        // run 是就地定义的临时小函数：算一次直接/可分离卷积的误差与 8 轮平均耗时，并返回平滑结果
        // [&] 表示内部可直接使用外面的 src、raw、summary 等变量；k 用于区分高斯核(k>0)与 Sobel(k=0)
        auto run = [&](string name, const Kernel& v, const Kernel& u, int k) {
            Image kernel = outerProduct(v, u);
            Image a = convolution2D(src, kernel, border);
            Image b = separableConvolution(src, v, u, border);
            double error = norm(a, b, NORM_INF);
            double rmse = norm(a, b, NORM_L2) / sqrt(src.total());
            CV_Assert(error < 1e-9);
            double total[2] = {};
            for (int r = 0; r < repeats; ++r) {
                double ms[2];
                // 交替测量顺序，预热和误差计算不计时。
                for (int order = 0; order < 2; ++order) {
                    int i = (r + order) % 2;
                    auto start = Clock::now();
                    Image out = i == 0 ? convolution2D(src, kernel, border)
                                       : separableConvolution(src, v, u, border);
                    ms[i] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                    total[i] += ms[i];
                }
                raw << result.mode << ',' << name << ',' << r + 1 << ',' << ms[0] << ',' << ms[1] << '\n';
            }
            double d = total[0] / repeats, s = total[1] / repeats;
            summary << result.mode << ',' << name << ',' << error << ',' << rmse
                    << ',' << d << ',' << s << ',' << d / s << ',';
            if (k) {
                result.directMs.push_back(d);
                result.sepMs.push_back(s);
                summary << k / 2.0;
            }
            summary << '\n';
            return a;
        };
        for (int k : {5, 15, 31}) {
            double sigma = (k - 1) / 6.0;
            Kernel g = gaussianKernel(k, sigma);
            result.blur.push_back(run(std::to_string(k), g, g, k));
        }
        result.gx = run("SobelX", smooth, diff, 0); // 竖直平滑 [1,2,1] + 水平差分 [1,0,-1] -> 水平梯度 Gx
        result.gy = run("SobelY", diff, smooth, 0); // 交换两个向量 -> 竖直梯度 Gy
        magnitude(result.gx, result.gy, result.mag); // 梯度幅值 sqrt(Gx^2 + Gy^2)
        data.push_back(result);
    }
    plotQ1_1(src, data, folder); // 拼图排版放在 plot_q1.cpp 中完成
    cout << "Saved results in " << folder << '\n';
    return 0;
}

// 1.2 实验流程：两张 256 图 -> 中心化 DFT -> 频谱可视化 -> 四组幅相重建 -> 写 CSV 并调绘图
int runQ1_2() {
    // 1) 读入两张 256×256 灰度图并转为浮点（lenaF/camanF 专门留着算完整重建浮点误差）
    Mat lena8 = imread("data/q1/lena_256.png", cv::IMREAD_UNCHANGED);
    Mat caman8 = imread("data/q1/cameraman_256.png", cv::IMREAD_UNCHANGED);
    if (lena8.size() != Size(256, 256) || lena8.type() != CV_8UC1 ||
        caman8.size() != Size(256, 256) || caman8.type() != CV_8UC1) {
        cerr << "Run from the project root with data/q1/lena_256.png and cameraman_256.png.\n";
        return 1;
    }
    cv::utils::fs::createDirectories(folder2);

    Image lenaF, camanF;
    lena8.convertTo(lenaF, CV_64F);
    caman8.convertTo(camanF, CV_64F);

    // 2) 分别对两张图做中心化二维 DFT，拆出幅度谱 mag 与相位谱 phase
    freq::Spectrum sL = freq::centeredDft(lena8);
    freq::Spectrum sC = freq::centeredDft(caman8);

    // 3) 频谱可视化：对数幅度谱与相位谱各存一张 256×256 灰度图
    ImageFreqResult L, C;
    L.name = "Lena";      L.fileTag = "lena";
    C.name = "Cameraman"; C.fileTag = "caman";
    L.orig8 = lena8;      C.orig8 = caman8;

    double logMinL, logMaxL, logMinC, logMaxC;
    L.logMag8 = freq::logMagnitudeToU8(sL.mag, logMinL, logMaxL);
    C.logMag8 = freq::logMagnitudeToU8(sC.mag, logMinC, logMaxC);
    L.phase8 = freq::phaseToU8(sL.phase);
    C.phase8 = freq::phaseToU8(sC.phase);

    // 4) 四组重建实验：调用同一个 reconstruct，只更换传入的幅度矩阵与相位矩阵
    L.full = freq::reconstruct(sL.mag, sL.phase); // (a) 完整重建：原幅度 + 原相位
    C.full = freq::reconstruct(sC.mag, sC.phase);

    Mat zeroPhase = Mat::zeros(256, 256, CV_64F);
    L.magOnly = freq::reconstruct(sL.mag, zeroPhase);
    C.magOnly = freq::reconstruct(sC.mag, zeroPhase);

    Mat oneMag = Mat::ones(256, 256, CV_64F);
    L.phaseOnly = freq::reconstruct(oneMag, sL.phase);
    C.phaseOnly = freq::reconstruct(oneMag, sC.phase);

    freq::ReconResult dLC = freq::reconstruct(sL.mag, sC.phase);
    freq::ReconResult dCL = freq::reconstruct(sC.mag, sL.phase);

    // 5) 在浮点精度下计算 (a) 与原图的最大绝对误差，校验整条变换链路正确（误差应远小于 1e-9）
    L.fullMaxErr = norm(L.full.image, lenaF, NORM_INF);
    C.fullMaxErr = norm(C.full.image, camanF, NORM_INF);
    double rmseAL = norm(L.full.image, lenaF, NORM_L2) / sqrt(lenaF.total());
    double rmseAC = norm(C.full.image, camanF, NORM_L2) / sqrt(camanF.total());
    CV_Assert(L.fullMaxErr < 1e-9 && C.fullMaxErr < 1e-9);

    // (b) 原始动态范围过大，显示上限取 P99；这里的上限同时用于出图和写 CSV
    L.magOnlyDispMax = freq::percentile(L.magOnly.image, 0.99);
    C.magOnlyDispMax = freq::percentile(C.magOnly.image, 0.99);

    plotQ1_2(folder2, L, C, dLC, dCL); // 调 plot_q1.cpp 完成全部拼图排版

    // 6) 写 CSV：先写频谱统计（含直流分量核对），再写 8 组重建统计
    ofstream specCsv(folder2 + "spectrum_stats.csv");
    CV_Assert(specCsv);
    specCsv << setprecision(15)
            << "image,dc_magnitude,pixel_sum,dc_rel_err,log_mag_min,log_mag_max,phase_min,phase_max\n";
    auto writeSpecRow = [&](const string& name, const freq::Spectrum& s, const Image& f,
                            double lmin, double lmax) {
        double dc = s.mag.at<double>(128, 128), psum = sum(f)[0];
        double pmin, pmax;
        minMaxLoc(s.phase, &pmin, &pmax);
        specCsv << name << ',' << dc << ',' << psum << ',' << fabs(dc - psum) / psum << ','
                << lmin << ',' << lmax << ',' << pmin << ',' << pmax << '\n';
    };
    writeSpecRow("lena_256", sL, lenaF, logMinL, logMaxL);
    writeSpecRow("cameraman_256", sC, camanF, logMinC, logMaxC);

    ofstream csv(folder2 + "summary.csv");
    CV_Assert(csv);
    csv << setprecision(15)
        << "case,image,amp_source,phase_source,max_abs_err_vs_orig,rmse_vs_orig,min_val,max_val,mean_val,disp_min,disp_max,max_imag_residual\n";
    auto writeRow = [&](const string& cs, const string& img, const string& as, const string& ps,
                        const freq::ReconResult& r, const Image& orig, bool checkErr,
                        double dmin, double dmax) {
        csv << cs << ',' << img << ',' << as << ',' << ps << ',';
        if (checkErr)
            csv << norm(r.image, orig, NORM_INF) << ',' << norm(r.image, orig, NORM_L2) / sqrt(orig.total());
        else
            csv << ',';
        csv << ',' << r.minVal << ',' << r.maxVal << ',' << r.meanVal << ','
            << dmin << ',' << dmax << ',' << r.maxImagResidual << '\n';
    };
    writeRow("a_full", "lena_256", "Lena", "Lena", L.full, lenaF, true, L.full.minVal, L.full.maxVal);
    writeRow("a_full", "cameraman_256", "Cameraman", "Cameraman", C.full, camanF, true, C.full.minVal, C.full.maxVal);
    writeRow("b_mag_only", "lena_256", "Lena", "Zero", L.magOnly, lenaF, false, L.magOnly.minVal, L.magOnlyDispMax);
    writeRow("b_mag_only", "cameraman_256", "Cameraman", "Zero", C.magOnly, camanF, false, C.magOnly.minVal, C.magOnlyDispMax);
    writeRow("c_phase_only", "lena_256", "One", "Lena", L.phaseOnly, lenaF, false, L.phaseOnly.minVal, L.phaseOnly.maxVal);
    writeRow("c_phase_only", "cameraman_256", "One", "Cameraman", C.phaseOnly, camanF, false, C.phaseOnly.minVal, C.phaseOnly.maxVal);
    writeRow("d_swap", "lena_amp_caman_phase", "Lena", "Cameraman", dLC, lenaF, false, dLC.minVal, dLC.maxVal);
    writeRow("d_swap", "caman_amp_lena_phase", "Cameraman", "Lena", dCL, camanF, false, dCL.minVal, dCL.maxVal);

    cout << "(a) Lena max abs err = " << L.fullMaxErr << ", RMSE = " << rmseAL << '\n'
         << "(a) Cameraman max abs err = " << C.fullMaxErr << ", RMSE = " << rmseAC << '\n'
         << "Saved results in " << folder2 << endl;
    return 0;
}

// 综合补充实验流程：三种卷积方式（直接、可分离、频域 FFT）在同一图上核对等价性并比较耗时
int runQ1ConvCompare() {
    const string outDir = "results/q1_conv_fft/";
    Mat input = imread("data/q1/lena_512.png", cv::IMREAD_UNCHANGED);
    if (input.size() != Size(512, 512) || input.type() != CV_8UC1) {
        cerr << "Run from the project root with data/q1/lena_512.png.\n";
        return 1;
    }
    cv::utils::fs::createDirectories(outDir);
    Image src;
    input.convertTo(src, CV_64F);

    // 把单组参数的全部数据打包成一个 Case 结构体，方便后续按轮次交错调用
    struct Case {
        int border, k;
        string borderName;
        Kernel g;
        Image kernel, d0, s0, f0;
        double maxAbsSep, rmseSep, maxAbsFreq, rmseFreq;
        int fftRows, fftCols;
    };
    std::vector<Case> cases;
    for (int border : {cv::BORDER_CONSTANT, cv::BORDER_REPLICATE}) {
        for (int k : {5, 15, 31}) {
            Case c;
            c.border = border;
            c.k = k;
            c.borderName = (border == cv::BORDER_CONSTANT) ? "Zero" : "Replicate";
            double sigma = (k - 1) / 6.0;
            c.g = gaussianKernel(k, sigma);
            c.kernel = outerProduct(c.g, c.g);

            // 预热两次，第一次结果用于浮点误差核对（预热与误差计算不计时）
            convolution2D(src, c.kernel, border);
            c.d0 = convolution2D(src, c.kernel, border);
            c.s0 = separableConvolution(src, c.g, c.g, border);
            c.f0 = freq::convolveFreq(src, c.kernel, border);

            c.maxAbsSep = norm(c.d0, c.s0, NORM_INF);
            c.rmseSep = norm(c.d0, c.s0, NORM_L2) / sqrt(src.total());
            c.maxAbsFreq = norm(c.d0, c.f0, NORM_INF);
            c.rmseFreq = norm(c.d0, c.f0, NORM_L2) / sqrt(src.total());
            CV_Assert(c.maxAbsSep < 1e-9 && c.maxAbsFreq < 1e-8);

            int ry = k / 2;
            Mat ext;
            copyMakeBorder(src, ext, ry, ry, ry, ry, border | cv::BORDER_ISOLATED);
            c.fftRows = getOptimalDFTSize(ext.rows + k - 1);
            c.fftCols = getOptimalDFTSize(ext.cols + k - 1);
            cases.push_back(c);
        }
    }

    // 按轮次交错测量所有参数组并轮换组序与方法序，避免 CPU 频率随时间漂移只影响某几组
    double msAll[6][repeats][3] = {};
    for (int r = 0; r < repeats; ++r) {
        for (int ci = 0; ci < 6; ++ci) {
            int idx = (ci + r) % 6;
            Case& c = cases[idx];
            for (int step = 0; step < 3; ++step) {
                int m = (r + ci + step) % 3;
                auto start = Clock::now();
                Image tmp;
                if (m == 0) tmp = convolution2D(src, c.kernel, c.border);
                else if (m == 1) tmp = separableConvolution(src, c.g, c.g, c.border);
                else tmp = freq::convolveFreq(src, c.kernel, c.border);
                msAll[idx][r][m] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            }
        }
    }

    ofstream runsCsv(outDir + "runs.csv"), summaryCsv(outDir + "summary.csv");
    CV_Assert(runsCsv && summaryCsv);
    runsCsv << "border,k,trial,direct_ms,sep_ms,freq_ms\n" << setprecision(12);
    summaryCsv << setprecision(15)
               << "border,k,sigma,direct_ms,sep_ms,freq_ms,speedup_sep,speedup_freq"
               << ",max_abs_dir_sep,rmse_dir_sep,max_abs_dir_freq,rmse_dir_freq,fft_rows,fft_cols\n";

    std::vector<ConvCompareRow> rows;
    ConvTriple zero31, rep31;
    double sigma31 = 5.0;

    for (int i = 0; i < 6; ++i) {
        const Case& c = cases[i];
        for (int r = 0; r < repeats; ++r)
            runsCsv << c.borderName << ',' << c.k << ',' << (r + 1) << ','
                    << msAll[i][r][0] << ',' << msAll[i][r][1] << ',' << msAll[i][r][2] << '\n';

        double totD = 0.0, totS = 0.0, totF = 0.0;
        for (int r = 0; r < repeats; ++r) { totD += msAll[i][r][0]; totS += msAll[i][r][1]; totF += msAll[i][r][2]; }
        ConvCompareRow row;
        row.borderName = c.borderName;
        row.k = c.k;
        row.sigma = c.g.size() > 0 ? (c.k - 1) / 6.0 : 0.0;
        row.directMs = totD / repeats;
        row.sepMs = totS / repeats;
        row.freqMs = totF / repeats;
        row.maxAbsSep = c.maxAbsSep;
        row.rmseSep = c.rmseSep;
        row.maxAbsFreq = c.maxAbsFreq;
        row.rmseFreq = c.rmseFreq;
        row.fftRows = c.fftRows;
        row.fftCols = c.fftCols;

        summaryCsv << row.borderName << ',' << row.k << ',' << row.sigma << ','
                   << row.directMs << ',' << row.sepMs << ',' << row.freqMs << ','
                   << row.directMs / row.sepMs << ',' << row.directMs / row.freqMs << ','
                   << row.maxAbsSep << ',' << row.rmseSep << ','
                   << row.maxAbsFreq << ',' << row.rmseFreq << ','
                   << row.fftRows << ',' << row.fftCols << '\n';

        if (c.k == 31) {
            ConvTriple t{c.d0, c.s0, c.f0};
            if (c.border == cv::BORDER_CONSTANT) zero31 = t;
            else { rep31 = t; sigma31 = row.sigma; }
        }
        rows.push_back(row);
    }

    plotQ1ConvCompare(outDir, src, sigma31, zero31, rep31, rows);
    cout << "Saved frequency-domain convolution comparison in " << outDir << endl;
    return 0;
}
