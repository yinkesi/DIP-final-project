// 2.2 / 2.3 扩展模块（LoG、自写过零点、一致性指标、定位偏移）的单元测试
#include "../q2_edge/core/operators.h"
#include <cassert>
#include <cmath>
#include <iostream>

using namespace edge;

int main() {
    // 1. LoG 核均值归零：常数灰度图响应应接近 0，不产生假过零点
    {
        Image flat(64, 64, 128.0);
        Image resp = laplacianOfGaussian(flat, 11, 1.5);
        double minV, maxV;
        cv::minMaxLoc(resp, &minV, &maxV);
        assert(std::max(std::abs(minV), std::abs(maxV)) < 1e-9);

        Image zeroMag(64, 64, 0.0);
        cv::Mat1b zc = zeroCrossing(resp, 0.0, zeroMag, 0.0);
        assert(cv::countNonZero(zc) == 0);
    }

    // 2. 过零点梯度门限：弱噪声过零点被抑制，但强边缘上的过零点仍保留
    {
        Image edgeImg(80, 80);
        for (int y = 0; y < 80; ++y) {
            for (int x = 0; x < 80; ++x) {
                double base = x < 40 ? 20.0 : 220.0;
                // 叠加确定性的微小波纹模拟平坦区弱起伏（非随机，保证测试可复现）
                double wave = 2.0 * std::sin(1.7 * x + 0.9 * y);
                edgeImg(y, x) = base + wave;
            }
        }
        Image logResp = laplacianOfGaussian(edgeImg, 11, 1.5);
        Gradient grad = sobelGradient(edgeImg);
        cv::Mat1b noGate = zeroCrossing(logResp, 1.0, grad.magnitude, 0.0);
        cv::Mat1b gated = zeroCrossing(logResp, 1.0, grad.magnitude, 80.0);
        int nNo = cv::countNonZero(noGate), nGate = cv::countNonZero(gated);
        std::cout << "zero-crossings: no_gate=" << nNo << " gated=" << nGate << '\n';
        assert(nGate > 0 && nGate < nNo);
        // 阶跃边缘（x 约 40）附近仍应保留过零点
        cv::Mat1b band = gated(cv::Rect(34, 5, 12, 70));
        assert(cv::countNonZero(band) > 0);
    }

    // 3. compareEdges：手算 TP/FP/FN 核对 IoU、精确率、召回率精确值
    {
        cv::Mat1b a(3, 3, uchar(0)), b(3, 3, uchar(0));
        a(0, 0) = a(0, 1) = a(1, 0) = 255;  // |E| = 3
        b(0, 0) = b(2, 2) = 255;             // |C| = 2，交集只有 (0,0) -> TP=1, FP=2, FN=1
        Metrics m = compareEdges(a, b, 4);
        assert(m.edgePixels == 3 && m.fpPixels == 2 && m.fnPixels == 1);
        assert(std::abs(m.iou - 0.25) < 1e-12);
        assert(std::abs(m.precision - 1.0 / 3.0) < 1e-12);
        assert(std::abs(m.recall - 0.5) < 1e-12);
        assert(std::abs(m.edgeRatio - 3.0 / 9.0) < 1e-12);
    }

    // 4. 定位偏移测量：平行下移 1 像素的长线，平均距离应精确为 1.0 像素
    {
        cv::Mat1b ref(20, 30, uchar(0)), det(20, 30, uchar(0));
        for (int x = 4; x < 26; ++x) {
            ref(8, x) = 255;
            det(9, x) = 255;
        }
        OffsetStats s = measureOffset(det, ref, 3.0);
        std::cout << "parallel line shift: meanOffset=" << s.meanOffsetPx
                  << " within2=" << s.within2pxRatio << '\n';
        assert(std::abs(s.meanOffsetPx - 1.0) < 1e-9);
        assert(std::abs(s.within2pxRatio - 1.0) < 1e-9);
    }

    // 5. BFS 结果集合包含性质：StrongOnly ⊆ BFS ⊆ LowOnly
    {
        Image nms(40, 40, 0.0);
        for (int y = 5; y < 35; ++y) {
            nms(y, 15) = (y % 3 == 0) ? 120.0 : 80.0;  // 强弱交替的一条长线
        }
        Result r = detect({nms, Image(40, 40, 0.0)}, 50, 100, false);
        cv::Mat1b strongOnly, lowOnly;
        cv::compare(r.labels, cv::Scalar(Strong), strongOnly, cv::CMP_EQ);
        cv::compare(r.labels, cv::Scalar(0), lowOnly, cv::CMP_NE);
        for (int y = 0; y < 40; ++y) {
            for (int x = 0; x < 40; ++x) {
                bool inS = strongOnly(y, x) != 0, inB = r.edges(y, x) != 0, inL = lowOnly(y, x) != 0;
                assert(!inS || inB);   // S ⊆ B
                assert(!inB || inL);   // B ⊆ L
            }
        }
    }

    std::cout << "[PASS] test_q2_operators: all assertions passed.\n";
    return 0;
}
