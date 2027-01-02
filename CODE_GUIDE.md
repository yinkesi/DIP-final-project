# 从一张图读懂三道题

建议打开两个窗口，左边看代码，右边看对应的结果图。先从每题的 main.cpp 找调用顺序，再进入 core 看每个像素或坐标是怎样算出来的。plot 文件只负责排版和显示。

| 想看什么 | 程序从哪里开始 | 打开哪张结果图 |
|---|---|---|
| 1.1 直接卷积与可分离卷积 | [runQ1_1](q1_conv_freq/main.cpp) | [边界差异](results/q1_1/border.png) · [梯度](results/q1_1/sobel.png) |
| 1.2 频谱与重建 | [runQ1_2](q1_conv_freq/main.cpp) | [幅相交换](results/q1_2/mag_phase_swap.png) |
| 卷积定理拓展 | [runQ1ConvCompare](q1_conv_freq/main.cpp) | [误差](results/q1_conv_fft/equiv_check.png) |
| 2.1 Canny 五步 | [runQ2_1](q2_edge/main.cpp) | [中间结果](results/q2_1/overview.png) · [细节](results/q2_1/nms_zoom.png) |
| 2.2 算子对比 | [runQ2_2](q2_edge/main.cpp) | [建筑](results/q2_2/building_compare_all.png) · [遥感](results/q2_2/pan_town_compare_all.png) |
| 2.3 噪声实验 | [runQ2_3](q2_edge/main.cpp) | [平滑尺度](results/q2_3/curve_sigma_iou.png) · [阈值](results/q2_3/curve_threshold_iou.png) |
| 3.1–3.2 特征与筛选 | [extractFeatures → knnCandidates → ratioFilter](q3_stitching/features_match.cpp) | [匹配对比](results/q3/matches_compare.png) |
| 3.3 单应矩阵 | [estimateRansacSelf](q3_stitching/core/homography.cpp) | [粗差对比](results/q3/ransac_vs_ls.png) |
| 3.4–3.5 拼接与质量 | [runQ3Final](q3_stitching/main.cpp) | [覆盖拼接](results/q3/panorama.png) · [接缝放大](results/q3/seam_zoom.png) |

## 第一题，先追踪一个输出像素

在 [convolution.cpp](q1_conv_freq/core/convolution.cpp) 中，gaussianKernel 生成和为 1 的一维向量，outerProduct 把列向量和行向量相乘。convolution2D 把核上下、左右都翻转后做加权求和。separableConvolution 先横向算出临时图，再纵向算出结果。对 5×5 的可分离核，每个像素从 25 次乘法减到 10 次。只有能写成一个外积的核才能直接这样拆。

高斯核对称，忘记翻转也能得到相同结果。试着看 [第一题测试](tools/test_q1.cpp) 的非对称核。输入只有一个亮点时，输出应保持核原来的朝向。再看 Sobel 差分向量，翻转后算的是右减左。所有误差都在灰度截断之前比较。

[频域代码](q1_conv_freq/core/fourier.cpp) 有两条独立路径。

- centeredDft 对本题偶数尺寸图像乘正负交替的棋盘格，让直流分量落在中心。reconstruct 用幅度和相位恢复复数频谱，再逆变换并乘回棋盘格。仅相位时把幅度置 1，仅幅度时把相位置 0。显示拉伸只用于出图。
- convolveFreq 先按边界规则扩图，再补零、做复数频谱乘法和逆变换。裁切时要同时算上扩图偏移和核中心偏移。它不依赖核的可分离性。

## 第二题，跟踪一个弱边缘

[核心实现](q2_edge/core/canny.cpp) 复用第一题的平滑与差分。坐标写作 (x,y)，矩阵访问顺序是 (y,x)。sobelGradient 给出幅值及弧度方向，nonMaxSuppression 沿梯度方向比较两侧邻居。传入 false 时量化到四个方向，传入 true 时按实际方向做线性插值。

doubleThreshold 把像素标成 0、128 或 255。hysteresisBFS 从所有强点出发，只把八邻域内可达的弱点接进来。比如强、弱、弱连续排列时，两个弱点都会留下。中间断开且没有别的通路时，末端弱点就会被舍弃。

[operators.cpp](q2_edge/core/operators.cpp) 里 zeroCrossing 检查二阶响应换号，officialCanny 提供对照。2.2 的交并比衡量与官方输出的重合程度，2.3 改用无噪图的检测结果作参考。两种参考都没有人工标注，不能把交并比直接称为真实准确率。

## 第三题，跟踪一对匹配点

先看 [main.cpp](q3_stitching/main.cpp) 开头的参数和 runQ3Final。trial0 到 trial4 依次考察照片顺序、缩放、检测器、最近邻距离比和稳健估计参数。

1. 在每张图上提取 SIFT 描述子。保留最近邻距离小于次近邻距离 0.75 倍的候选，排除两个候选几乎同样相似的情况。
2. [solveDLTNormalized](q3_stitching/core/homography.cpp) 先把点移到原点附近并统一尺度，求解后恢复原坐标。RANSAC 反复抽四对点拟合，用 3 像素重投影阈值统计支持该矩阵的点，再用内点重新拟合和细化。
3. chainToReference 规定每个 H 从当前帧指向下一帧。以第三帧为基准，第一帧的点先乘 H12 再乘 H23，列向量写作 H23 × H12 × p。第四帧回到第三帧要乘 H34 的逆矩阵。
4. [computeCanvasTransform](q3_stitching/core/warp.cpp) 用所有角点决定画布和平移量。warpBilinearSelf 从画布像素反查原图坐标，对四邻点加权。独立掩码区分有效黑色像素和空白。先看直接覆盖，再比较[羽化](results/q3/panorama_feather.png)和[选缝](results/q3/panorama_seam.png)。

注意两种误差的区别。[插值对照](results/q3/warp_self_vs_cv.csv) 固定变换矩阵，只换投影实现。[单应矩阵对照](results/q3/homography_panorama_compare.csv) 改变整条变换链，点位偏移也会影响整幅图的误差。局部低重投影误差无法保证近景无视差。

## 自检时看什么

在项目根目录执行 `.\verify.bat`。先跑四个 C++ 测试，再按 [输出清单](tools/expected.txt) 检查已保存的图片与表格。清单第一列为数据行数，0 表示图片。[检查程序](tools/check_results.cpp) 会重新计算部分交并比，核对卷积和重建误差、内点率及全景尺寸。失败时看第一处错误和文件名。此命令不重新生成实验图。

完整复现请按 [README](README.md) 在项目副本运行。修改输入照片、实验组数或输出文件名后，需要相应更新清单和测试预期。
