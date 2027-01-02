#include "fourier.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

// 所有函数都属于 freq 命名空间，外部调用时写成 freq::函数名
namespace freq {

// 生成 (-1)^(x+y) 棋盘格矩阵：行列之和为偶数填 +1，为奇数填 -1
cv::Mat checkerSign(int rows, int cols) {
    cv::Mat sign(rows, cols, CV_64F);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x)
            sign.at<double>(y, x) = ((x + y) % 2 == 0) ? 1.0 : -1.0;
    return sign;
}

// 中心化正变换：灰度图 -> 乘棋盘格 -> DFT -> 拆成幅度矩阵与相位矩阵
Spectrum centeredDft(const cv::Mat& gray8u) {
    CV_Assert(gray8u.type() == CV_8UC1); // 只接收 8 位单通道灰度图
    cv::Mat f, centered;
    gray8u.convertTo(f, CV_64F);         // 转成双精度浮点，避免卷积/频域计算精度损失
    centered = f.mul(checkerSign(f.rows, f.cols)); // .mul() 是逐像素相乘（* 是矩阵乘法，不能用）

    cv::Mat spec;
    // DFT_COMPLEX_OUTPUT 让输出为双通道矩阵（通道 0 存实部 R，通道 1 存虚部 I）
    cv::dft(centered, spec, cv::DFT_COMPLEX_OUTPUT);
    std::vector<cv::Mat> parts;
    cv::split(spec, parts);              // 把双通道拆成两张独立的单通道矩阵

    Spectrum s;
    cv::magnitude(parts[0], parts[1], s.mag); // 幅度 = sqrt(R^2 + I^2)
    s.phase.create(f.rows, f.cols, CV_64F);
    for (int y = 0; y < f.rows; ++y)
        for (int x = 0; x < f.cols; ++x)
            // atan2(虚部, 实部) 直接得到 (-pi, pi] 区间的相位角
            s.phase.at<double>(y, x) = std::atan2(parts[1].at<double>(y, x),
                                                  parts[0].at<double>(y, x));
    return s;
}

// 对数幅度谱出图：ln(1+|F|) 压缩动态范围后线性映射到 0~255（存图前必须转 CV_8U）
cv::Mat logMagnitudeToU8(const cv::Mat& mag, double& logMin, double& logMax) {
    cv::Mat logMag, scaled, u8;
    // cv::log 为自然对数，与 log10 只差正常数倍 ln(10)，min-max 显示后完全一致
    cv::log(mag + 1.0, logMag);
    cv::minMaxLoc(logMag, &logMin, &logMax); // 把最小最大值写回引用参数，供调用者记录
    // 先赋给 cv::Mat scaled 再调 convertTo（直接对减法表达式调 convertTo 编译不过）
    scaled = (logMag - logMin) * (255.0 / (logMax - logMin));
    scaled.convertTo(u8, CV_8U);
    return u8;
}

// 相位谱出图：把 [-pi, pi] 线性拉伸到 [0,255]
cv::Mat phaseToU8(const cv::Mat& phase) {
    cv::Mat scaled, u8;
    scaled = (phase + CV_PI) * (255.0 / (2.0 * CV_PI));
    scaled.convertTo(u8, CV_8U);
    return u8;
}

// 由幅度与相位做逆变换重建空域图像（a/b/c/d 四组实验共用的核心函数）
ReconResult reconstruct(const cv::Mat& mag, const cv::Mat& phase) {
    CV_Assert(mag.size() == phase.size() && mag.type() == CV_64F && phase.type() == CV_64F);
    cv::Mat re(mag.size(), CV_64F), im(mag.size(), CV_64F);
    for (int y = 0; y < mag.rows; ++y) {
        // ptr<double>(y) 取第 y 行首元素地址，pm[x] 等价于 mag.at<double>(y,x)，大循环里更快
        const double* pm = mag.ptr<double>(y);
        const double* pp = phase.ptr<double>(y);
        double* pr = re.ptr<double>(y);
        double* pi = im.ptr<double>(y);
        for (int x = 0; x < mag.cols; ++x) {
            // 欧拉公式：A * e^(j*phi) = A*cos(phi) + j*A*sin(phi)
            pr[x] = pm[x] * std::cos(pp[x]);
            pi[x] = pm[x] * std::sin(pp[x]);
        }
    }

    std::vector<cv::Mat> inPlanes{re, im};
    cv::Mat spec, spatialComplex;
    cv::merge(inPlanes, spec); // 把实部、虚部两张单通道矩阵合成双通道复数矩阵
    // DFT_SCALE 使逆变换乘 1/(M*N)，不乘则会放大 65536 倍
    cv::idft(spec, spatialComplex, cv::DFT_INVERSE | cv::DFT_SCALE);

    std::vector<cv::Mat> outParts;
    cv::split(spatialComplex, outParts);

    ReconResult r;
    // 因为输入频谱是中心化的，直接 idft 会多出 (-1)^(x+y) 因子，空域再乘一次即还原
    r.image = outParts[0].mul(checkerSign(mag.rows, mag.cols));
    r.maxImagResidual = cv::norm(outParts[1], cv::NORM_INF); // 检查虚部是否接近 0
    cv::minMaxLoc(r.image, &r.minVal, &r.maxVal);
    r.meanVal = cv::mean(r.image)[0];
    return r;
}

// 把 [minVal, maxVal] 线性映射到 [0,255]，越界像素截断（convertTo 内部按 alpha*x+beta 计算并四舍五入）
cv::Mat minMaxToU8(const cv::Mat& src, double minVal, double maxVal) {
    cv::Mat clipped, u8;
    clipped = cv::min(cv::max(src, cv::Scalar(minVal)), cv::Scalar(maxVal)); // 夹在 [minVal, maxVal] 内
    clipped.convertTo(u8, CV_8U, 255.0 / (maxVal - minVal), -minVal * 255.0 / (maxVal - minVal));
    return u8;
}

// 计算分位数：nth_element 只把第 k 小元素放到正确位置，比完整排序更快
double percentile(const cv::Mat& src, double q) {
    CV_Assert(src.type() == CV_64F && q >= 0.0 && q <= 1.0);
    std::vector<double> v(src.begin<double>(), src.end<double>());
    size_t k = static_cast<size_t>(q * (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

// 频域卷积：利用卷积定理（空域卷积 = 频域相乘再逆变换），算出与 1.1 空域卷积一致的线性卷积
cv::Mat convolveFreq(const cv::Mat& srcF, const cv::Mat& kernel, int border) {
    CV_Assert(srcF.type() == CV_64F && kernel.type() == CV_64F);
    CV_Assert(kernel.rows % 2 == 1 && kernel.cols % 2 == 1); // 核边长为奇数才有中心点
    int ry = kernel.rows / 2, rx = kernel.cols / 2;          // 核半径（如 K=31 时 r=15）
    int mode = (border == cv::BORDER_CONSTANT) ? cv::BORDER_CONSTANT : cv::BORDER_REPLICATE;

    // 1) 边界处理：先按指定模式（补零或复制边缘）外扩 r 圈，与 1.1 空域卷积的邻域取值范围一致
    cv::Mat ext;
    cv::copyMakeBorder(srcF, ext, ry, ry, rx, rx, mode | cv::BORDER_ISOLATED);

    // 2) 补零防混叠：DFT 默认周期延拓，直接相乘得到的是循环卷积；补零到 >= 信号长+核长-1 才不会首尾串扰
    //    getOptimalDFTSize 选含 2/3/5 因子的尺寸，让 FFT 跑得最快
    int M = cv::getOptimalDFTSize(ext.rows + kernel.rows - 1);
    int N = cv::getOptimalDFTSize(ext.cols + kernel.cols - 1);

    cv::Mat imgPad = cv::Mat::zeros(M, N, CV_64F); // 全零大画布
    cv::Mat kerPad = cv::Mat::zeros(M, N, CV_64F);
    ext.copyTo(imgPad(cv::Rect(0, 0, ext.cols, ext.rows)));       // 贴到大画布左上角（Rect 参数为 x,y,宽,高）
    kernel.copyTo(kerPad(cv::Rect(0, 0, kernel.cols, kernel.rows))); // 核原样放左上角，不需要手动翻转

    // 3) 图像与核分别做 DFT（频域乘法不需要把频谱居中，居中只是为了画图好看）
    cv::Mat F_img, F_ker;
    cv::dft(imgPad, F_img, cv::DFT_COMPLEX_OUTPUT);
    cv::dft(kerPad, F_ker, cv::DFT_COMPLEX_OUTPUT);

    // 4) 复数频谱逐点相乘：(a+jb)(c+jd) = (ac-bd) + j(ad+bc)
    //    不能用 .mul()，因为它只是两个通道各自相乘，不符合复数乘法规则
    std::vector<cv::Mat> a, b;
    cv::split(F_img, a); // a[0] 实部，a[1] 虚部
    cv::split(F_ker, b);
    cv::Mat re(M, N, CV_64F), im(M, N, CV_64F);
    for (int y = 0; y < M; ++y) {
        const double* ar = a[0].ptr<double>(y);
        const double* ai = a[1].ptr<double>(y);
        const double* br = b[0].ptr<double>(y);
        const double* bi = b[1].ptr<double>(y);
        double* pr = re.ptr<double>(y);
        double* pi = im.ptr<double>(y);
        for (int x = 0; x < N; ++x) {
            pr[x] = ar[x] * br[x] - ai[x] * bi[x]; // 新实部 ac - bd（注意 j^2=-1 所以这里是减号）
            pi[x] = ar[x] * bi[x] + ai[x] * br[x]; // 新虚部 ad + bc
        }
    }

    // 5) 逆变换回空间域：带 DFT_SCALE 自动除以 M*N
    std::vector<cv::Mat> prodIn{re, im};
    cv::Mat prod, zc;
    cv::merge(prodIn, prod);
    cv::idft(prod, zc, cv::DFT_INVERSE | cv::DFT_SCALE);

    // 6) 取实部并裁剪对齐：由于前面外扩了 r 圈、核从 0 号索引起算，空域 out(y,x) 对应 z(y+2r, x+2r)
    std::vector<cv::Mat> zParts;
    cv::split(zc, zParts);
    cv::Rect roi(2 * rx, 2 * ry, srcF.cols, srcF.rows); // Rect(x, y, 宽, 高)
    // .clone() 把这块子区域像素拷贝成独立矩阵返回，避免带着大画布内存的跨行步长
    return zParts[0](roi).clone();
}

}
