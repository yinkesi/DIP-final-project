// 2.1 自实现 Canny 的合成样例单元测试（不依赖测试图文件，直接构造小矩阵验证）
// 编译运行方式见 tools/run_tests.bat。
#include "../q2_edge/core/canny.h"
#include <cassert>
#include <cmath>
#include <iostream>

using namespace edge;

int main() {
    // 1. 四方向 NMS 量化：覆盖 0/45/90/135 四个方向以及负角度折叠
    const double angles[] = {0, CV_PI / 4, CV_PI / 2, 3 * CV_PI / 4, CV_PI - 0.1, -0.1};
    for (double a : angles) {
        Gradient g{Image(7, 7, 5.0), Image(7, 7, a)};
        int cx = 3, cy = 3;
        int dir = int((a + CV_PI / 8) / (CV_PI / 4)) % 4;
        const int dx[] = {1, 1, 0, -1}, dy[] = {0, 1, 1, 1};
        g.magnitude(cy + dy[dir], cx + dx[dir]) = 9;
        g.magnitude(cy - dy[dir], cx - dx[dir]) = 8;
        g.magnitude(cy, cx) = 10;
        Image out = nonMaxSuppression(g, false);
        assert(out(cy, cx) == 10 && cv::countNonZero(out) == 1);
    }

    // 2. 平台相等时只保留一个像素（防止 2 像素宽边缘残留）
    {
        Gradient g{Image(7, 7, 1.0), Image(7, 7, 0.0)};
        g.magnitude(3, 3) = 10;
        g.magnitude(3, 4) = 10;
        assert(cv::countNonZero(nonMaxSuppression(g, false)) == 1);
    }

    // 3. 斜向理想脊线（角度 atan(0.5) 约 26.565°）：亚像素插值比四方向更贴合理想像素数
    {
        Image m(31, 31, 0.0), a(31, 31, std::atan(0.5));
        for (int y = 2; y < 29; ++y) {
            for (int x = 2; x < 29; ++x) {
                double d = y - 0.5 * x - 5.0;
                m(y, x) = 100 * std::exp(-d * d / 1.5);
            }
        }
        Image four = nonMaxSuppression({m, a}, false);
        Image interp = nonMaxSuppression({m, a}, true);
        int ideal = 0;
        for (int y = 2; y < 29; ++y)
            for (int x = 2; x < 29; ++x)
                if (std::abs(y - 0.5 * x - 5.0) <= 0.5) ++ideal;
        std::cout << "oblique ridge pixels: ideal=" << ideal
                  << " four=" << cv::countNonZero(four)
                  << " interp=" << cv::countNonZero(interp) << '\n';
        assert(cv::countNonZero(interp) <= cv::countNonZero(four));
        assert(std::abs(cv::countNonZero(interp) - ideal) <= 2);
    }

    // 4. Sobel 梯度方向符号：右亮左暗阶跃处 Gx>0、Gy 接近 0
    {
        Image step(20, 20, 0.0);
        for (int y = 0; y < 20; ++y)
            for (int x = 10; x < 20; ++x) step(y, x) = 200;
        Gradient g = sobelGradient(step);
        assert(g.magnitude(10, 10) > 100);
        assert(g.angle(10, 10) > -0.05 && g.angle(10, 10) < 0.05);
    }

    // 5. 八邻域 BFS：跨图像边界的对角弱链被接上，孤立弱簇与非边缘 0 保留为 0
    {
        cv::Mat1b lab(8, 8, uchar(0));
        lab(0, 0) = Strong;
        lab(1, 1) = Weak;
        lab(2, 2) = Weak;
        lab(3, 3) = Weak;
        lab(4, 3) = Weak;
        lab(6, 6) = Weak;
        lab(7, 7) = Weak;
        cv::Mat1b out = hysteresisBFS(lab);
        assert(out(0, 0) && out(1, 1) && out(2, 2) && out(3, 3) && out(4, 3));
        assert(!out(6, 6) && !out(7, 7) && !out(1, 2));
        assert(cv::countNonZero(out) == 5);
    }

    std::cout << "[PASS] test_q2_canny: all assertions passed.\n";
    return 0;
}
