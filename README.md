# 《数字图像处理》期末大作业

> **[下载查看期末实验报告（PDF）](report/数字图像处理期末报告.pdf)** ｜ **[网页直接阅读报告（Markdown 图文版）](report/数字图像处理期末报告.md)**
>
> 报告以方式 A 发布于本仓库 `report/` 目录：PDF 推荐下载后用 PDF 阅读器打开（GitHub 网页若未内嵌预览，点页面右上角下载按钮即可）；Markdown 版图片全部引用仓库内相对路径，网页端点开即可直接图文预览。按题号查代码见[代码导读](CODE_GUIDE.md)。

---

## 一、基本信息

- **姓名**：刘鲁豪
- **学号**：2552047
- **Git 公开仓库链接**：[https://github.com/yinkesi/DIP-final-project](https://github.com/yinkesi/DIP-final-project)
- **实验报告提交方式**：方式 A（发布至 Git 公开仓库）。`report/` 目录下同时提供 PDF（`report/数字图像处理期末报告.pdf`）与网页直读 Markdown 版（`report/数字图像处理期末报告.md`，与 PDF 内容一致，配图使用仓库内相对路径），同时在 Canvas 课程平台（期末大作业提交入口）的提交说明中提交本仓库链接。
- **提交截止时间**：2027 年 1 月 11 日 08:00（北京时间）

---

## 二、仓库目录结构

```text
DIP-final-project/
├── README.md              # 本说明文件（环境、编译运行、自检与结果速览）
├── CODE_GUIDE.md          # 按题号查函数、流程和输出图
├── verify.bat             # 一键运行 C++ 单元测试与归档结果检查
├── .gitignore             # 忽略 build/ 编译产物、IDE 配置与缓存
├── build_q1.bat           # 第一题编译与运行脚本
├── build_q2.bat           # 第二题编译与运行脚本
├── build_q3.bat           # 第三题编译与分阶段运行脚本
├── q1_conv_freq/          # 第一题：空域卷积、可分离卷积与频域幅相分析
│   ├── core/              #   自实现卷积 convolution.* 与频域模块 fourier.*
│   ├── plot_q1.h/.cpp     #   拼图与曲线排版
│   └── main.cpp           #   入口（all / q1_1 / q1_2 / conv_fft）
├── q2_edge/               # 第二题：自实现 Canny、多算子对比与含噪参数敏感性分析
│   ├── core/              #   自实现 Canny（canny.*）与多算子/指标模块（operators.*）
│   ├── plot_q2.h/.cpp     #   中间图、局部放大、网格与统计曲线排版
│   └── main.cpp           #   入口（all / q2_1 / q2_2 / q2_3）
├── q3_stitching/          # 第三题：特征点匹配、单应矩阵估计与多图像透视拼接
│   ├── core/              #   自写归一化 DLT/RANSAC（homography.*）与双线性投影/接缝处理（warp.*）
│   ├── features_match.*   #   SIFT/ORB 提取、KNN 候选、比值筛选与链式变换
│   ├── plot_q3.h/.cpp     #   关键点、匹配、内点外点与全景对照排版
│   └── main.cpp           #   入口（all / trials / trial0~trial4 / final）
├── tools/                 # 纯 C++ 单元测试与归档结果检查（无 Python 依赖）
│   ├── env.bat            #   OpenCV 路径、链接库名与 PATH 统一配置
│   ├── run_tests.bat      #   编译并运行 4 个单元测试程序
│   ├── test_q1.cpp / test_q2_canny.cpp / test_q2_operators.cpp / test_q3_stitch.cpp
│   └── check_results.bat / check_results.cpp / expected.txt
├── data/                  # 测试图像（data/q1 三张、data/q2 四张官方图；data/q3 五张自拍照片）及来源说明
├── results/               # 程序运行生成的结果图、网格图与 CSV 数据表（已随仓库提供完整归档）
└── report/                # 最终实验报告（PDF 下载版 + Markdown 网页直读版，共用相对路径配图）
```

编译产物（`.o`、`.exe` 与运行时 DLL）全部生成在本地 `build/` 目录内，该目录已被 `.gitignore` 忽略，不上传到仓库。

---

## 三、运行环境与依赖

- **操作系统**：Windows 11 64 位
- **中央处理器（CPU）与内存**：Intel Core i9-14900HX，16 GB 内存（用于参考第一题运行耗时对比）
- **编程语言与版本**：C++17（MinGW-w64 GCC 8.1.0，核心算法统一 `g++ -std=c++17 -O2`）
- **关键依赖库与版本**：OpenCV **4.13.0** C++ 库（本机安装在 `D:\opencv\build\install`，链接库后缀 `4130`）
- **复现依赖说明**：所有必做实验、结果图、数据 CSV、2.3 统计曲线图与单元测试**全部由纯 C++ 程序完成，复现不需要 Python**。仅需 `g++` 编译器与 OpenCV 4.13（其他 MinGW GCC 或 OpenCV 版本亦可编译，链接库后缀不同时按 4.1 修改 `tools/env.bat` 即可）。

---

## 四、编译与运行步骤（C++ / OpenCV 环境）

### 4.1 前置条件

1. 终端能够直接调用 `g++`（即 MinGW-w64 的 `bin` 目录已加入系统 `PATH`）。
2. 本机安装 **OpenCV 4.13 MinGW 版**：
   - 若路径就是默认的 `D:\opencv\build\install`，无需额外配置；
   - 若安装在其他路径，请在运行编译脚本**之前**设置环境变量 `OPENCV_DIR` 指向 OpenCV 安装根目录（PowerShell 用 `$env:OPENCV_DIR="你的路径"`，CMD 用 `set OPENCV_DIR=你的路径`），`tools/env.bat` 会自动把 `%OPENCV_DIR%/include` 用于编译、把 `%OPENCV_DIR%/x64/mingw/lib` 用于链接，并把 `%OPENCV_DIR%/x64/mingw/bin` 加入本次会话 `PATH` 供运行调用。
   - 若 OpenCV 版本号后缀不是 `4130`（例如 4.10 为 `4100`），只需修改 `tools/env.bat` 中 `LIB_BASE` 和 `LIB_Q3` 两行里的 `-lopencv_*4130` 库名后缀（其余编译与测试批处理统一引用这两个变量）。
3. **所有运行命令均在仓库根目录执行**（代码内部以相对路径读取 `data/q1`、`data/q2`、`data/q3` 并写入 `results/`）。

### 4.2 第一次运行（自检随附结果，不重跑实验）

只想检查随附的代码和归档结果是否与报告一致时，在根目录执行：

```powershell
.\verify.bat
```

看到 `[OK] Unit tests and archived results verified.` 就表示四个 C++ 单元测试程序和现有输出检查均通过。也可单独运行 `.\tools\run_tests.bat` 或 `.\tools\check_results.bat`。检查项和输出清单见[代码导读](CODE_GUIDE.md)。该自检只向本地 `build/` 写入编译产物，不改动 `results/`。

### 4.3 重新生成实验

在仓库副本中依次执行以下命令，程序会替换 `results/` 下同名实验文件（建议先备份或比较归档 CSV 中的耗时）。所有脚本都从源码编译，遇到编译或链接错误会返回非零退出码。

```powershell
.\build_q1.bat run all
.\build_q2.bat run all
.\build_q3.bat run all
.\tools\check_results.bat
```

各脚本支持的模式与输出目录如下。第一个参数为 `run` 时第二个参数为模式（省略第二个参数时默认运行 `all`）；只编译不运行时直接执行不带参数的脚本（如 `.\build_q1.bat`）。

| 脚本 | 把 `all` 换成以下任一参数即可单独运行 | 输出目录 |
|---|---|---|
| `build_q1.bat` | `q1_1`、`q1_2`、`conv_fft` | `results/q1_1/`、`results/q1_2/`、`results/q1_conv_fft/` |
| `build_q2.bat` | `q2_1`、`q2_2`、`q2_3` | `results/q2_1/`、`results/q2_2/`、`results/q2_3/` |
| `build_q3.bat` | `trial0` 至 `trial4`、`trials`、`final` | `results/q3/trials/`、`results/q3/` |

只想重跑第三题正式拼接与对比（含 `results/q3/details/cv_chain_seam.png`），运行 `.\build_q3.bat run final`。`all` 模式会先依次运行五轮调参（`trial0`～`trial4`）再运行正式拼接（`final`），每个阶段在独立子进程中执行、失败后最多重试两次。`run_subprocess_log.txt` 在每次运行 `all` 时重新生成（覆盖旧文件），单次运行内各阶段的每次尝试（含失败重试）都会逐行记录，正常完成时每行应有 `success=1`；`trials` 模式的阶段日志另存为 `results/q3/run_trials_log.txt`（执行 `trials` 模式后生成）。单阶段运行（如 `run final`）不会自动重试。

### 4.4 编译与排错

- 可执行文件统一放在 `build/`（`q1.exe`、`q2.exe`、`q3.exe`）。直接在终端运行 exe 时需先把 OpenCV 的 `x64/mingw/bin` 加入当前终端的 `PATH`；通过脚本运行时由 `tools/env.bat` 自动临时设置。
- 找不到头文件时检查 `OPENCV_DIR` 下是否有 `include/opencv2/core.hpp`；链接失败时核对 `x64/mingw/lib` 下的库名后缀是否与 `tools/env.bat` 中的一致（库名统一写在 `env.bat`）。
- 主程序使用 C++17 和 `-O2`。针对本机 GCC 8.1 的编译器崩溃问题，部分绘图文件、第二题入口与第三题源文件额外关闭 `-fno-tree-vrp -fno-tree-ccp -fno-tree-copy-prop` 三个优化过程。第一题计时代码与卷积核心保持纯 `-O2`，单元测试使用 `-O1`。
- 第一题单元测试覆盖卷积方向、边界填充、频域卷积和逆变换；第二题覆盖梯度、方向插值、弱边缘连接、过零点和指标；第三题覆盖距离比筛选、矩阵求解、含粗差拟合、坐标链、投影、掩码与选缝。

### 4.5 如何比较两次运行

先对照 CSV 中的误差、像素数和内点数，再比较图片。耗时与加速比会随硬件和负载波动。第三题自写 RANSAC 固定随机种子为 42，跨 OpenCV 版本时 SIFT 特征点与匹配结果仍可能略有差异。下方表格与报告正文数值均取自随仓库提供的归档 CSV。

---

## 五、各题核心结果速览

完整原理推导、实验设置、图表分析与机理讨论见[实验报告 PDF](report/数字图像处理期末报告.pdf)。此处仅列关键数据摘要与代表性输出路径，方便快速核验；下表数值均直接取自随仓库提供的 CSV 文件。

### 第一题：图像空域卷积与频域幅相分析

- **测试图像**：`data/q1/lena_512.png`（512×512）、`data/q1/lena_256.png`（256×256）、`data/q1/cameraman_256.png`（256×256）
- **1.1 空域二维直接卷积与可分离卷积核心数值汇总**（边界填充方式：补零填充 `BORDER_CONSTANT`，取自 [summary.csv](results/q1_1/summary.csv)；高斯核 $\sigma=(K-1)/6$，8 轮交替计时取均值）：

| 卷积核尺寸 K | 高斯标准差 σ | 最大绝对误差 | 均方根误差（RMSE） | 二维直接卷积耗时（ms） | 可分离卷积耗时（ms） | 实测加速比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5×5 | 0.667 | $1.42\times10^{-13}$ | $2.89\times10^{-14}$ | 15.51 | 6.12 | 2.53（理论 2.50） |
| 15×15 | 2.333 | $3.98\times10^{-13}$ | $7.03\times10^{-14}$ | 92.65 | 9.82 | 9.44（理论 7.50） |
| 31×31 | 5.0 | $8.24\times10^{-13}$ | $1.36\times10^{-13}$ | 404.28 | 20.39 | 19.83（理论 15.50） |

  边缘复制边界（`BORDER_REPLICATE`）误差同样在 $10^{-13}$ 量级，K=31 实测加速比达 23.13；Sobel 直接/可分离最大误差精确为 0。边界对比实测：原图左上角灰度 169，K=31 补零后降至 48.77、边缘复制后保持 168.04。
- **1.2 二维 DFT 与幅相交换**：两张图完整重建最大绝对误差仅 $2.13\times10^{-12}$（Lena）与 $2.80\times10^{-12}$（Cameraman），直流幅度相对误差为 0，四组重建与交换图显示轮廓结构主要由相位承载、明暗能量与对比度主要由幅度承载。
- **自选拓展（卷积定理）**：自写频域补零防混叠卷积 `convolveFreq` 与 1.1 空域高斯卷积结果的最大绝对误差在 $3.5\times10^{-12}\sim6.2\times10^{-12}$，K=31 时频域 FFT 卷积较直接卷积加速约 12～13 倍。
- **关键结果文件路径**：
  - 图：[gaussian.png](results/q1_1/gaussian.png)、[border.png](results/q1_1/border.png)、[sobel.png](results/q1_1/sobel.png)、[timing.png](results/q1_1/timing.png)、[dft_spectra.png](results/q1_2/dft_spectra.png)、[mag_phase_swap.png](results/q1_2/mag_phase_swap.png)、[equiv_check.png](results/q1_conv_fft/equiv_check.png)
  - 数据：[1.1 summary.csv](results/q1_1/summary.csv)、[1.2 summary.csv](results/q1_2/summary.csv)、[conv_fft summary.csv](results/q1_conv_fft/summary.csv)

### 第二题：图像边缘检测与抗噪性能分析

- **测试图像**：`data/q2/building.png`（868×600）、`data/q2/pan_town.png`（512×512）、`data/q2/building_noise_s15.png`（868×600）、`data/q2/building_noise_s30.png`（868×600），均为 8 位单通道灰度图。
- **自实现 Canny 与 OpenCV 官方 `Canny` 一致性指标汇总**（同高斯核 $K=7,\sigma=1.0$、同阈值，官方输入同一张平滑图并开 `L2gradient=true`，数据取自 [2.2 summary.csv](results/q2_2/summary.csv)）：

| 测试图像 | 高斯标准差 σ | 高低阈值 $(T_{\text{low}}, T_{\text{high}})$ | 自实现边缘像素占比 | 官方结果边缘像素占比 | 交并比（IoU） |
| --- | :---: | :---: | :---: | :---: | :---: |
| `building.png` | 1.0 | (50, 100) | 7.82% | 7.89% | **0.9449** |
| `pan_town.png` | 1.0 | (35, 70) | 7.75% | 7.66% | **0.8639** |

  补充说明：上表为四方向量化 NMS。亚像素插值 NMS 与官方结果的 IoU 为 0.8693（建筑）和 0.7892（遥感）。自实现与官方差异的主要来源是把 `double` 平滑图四舍五入为 8 位喂给官方，控制变量让自实现也吃同一张 8 位平滑图时 IoU 升至 **0.9969（建筑）/ 0.9915（遥感）**。
- **2.3 噪声与阈值敏感性核心结论**（数据取自 [sigma_summary.csv](results/q2_3/sigma_summary.csv) 与 [threshold_summary.csv](results/q2_3/threshold_summary.csv)）：
  - 固定阈值 50/100 时，$\sigma_n=15$ 单图最佳平滑 $\sigma=1.0$（IoU **0.5765**），$\sigma_n=30$ 单图最佳平滑 $\sigma=1.5$（IoU **0.4392**）；噪声越强所需最优平滑越大，而过大 $\sigma$ 会因梯度幅值衰减与定位偏移导致漏检激增。（报告第 4 章按两幅含噪图**平均 IoU 最高**统一取 $\sigma=1.5$ 做后续双阈值实验，与此处各图各自最优口径不同、互不矛盾。）
  - 固定 $\sigma=1.5$ 时，双阈值 + BFS 在 7 组高低阈值组合作用于两档噪声的全部 14 组实验中严格满足伪边缘少于低阈值单阈值、漏检少于高阈值单阈值，且 ≤4px 孤立小碎片数比高阈值单阈值至少减少 **65.9%**、比低阈值单阈值至少减少 **81.5%**；各自最优阈值下 BFS 的最高 IoU 在两张含噪图上均排第一。
- **关键结果文件路径**：
  - 图：[overview.png（2.1 五步中间图总览）](results/q2_1/overview.png)、[02_direction.png（梯度方向伪彩色）](results/q2_1/02_direction.png)、[04_threshold_four.png（强/弱/非边缘分类）](results/q2_1/04_threshold_four.png)、[nms_zoom.png](results/q2_1/nms_zoom.png)、[building_compare_all.png（2.2 四算子总览）](results/q2_2/building_compare_all.png)、[pan_town_compare_all.png](results/q2_2/pan_town_compare_all.png)、[s15_sigma_grid.png（2.3 σ 网格）](results/q2_3/s15_sigma_grid.png)、[s30_sigma_grid.png](results/q2_3/s30_sigma_grid.png)、[s15_threshold_grid.png（2.3 阈值策略网格）](results/q2_3/s15_threshold_grid.png)、[s30_threshold_grid.png](results/q2_3/s30_threshold_grid.png)、[curve_sigma_iou.png](results/q2_3/curve_sigma_iou.png)、[curve_threshold_iou.png](results/q2_3/curve_threshold_iou.png)
  - 数据：[2.1 summary.csv](results/q2_1/summary.csv)、[2.2 summary.csv](results/q2_2/summary.csv)、[2.3 sigma_summary.csv](results/q2_3/sigma_summary.csv)、[2.3 threshold_summary.csv](results/q2_3/threshold_summary.csv)

### 第三题：特征点检测、匹配与多图像透视拼接

[最终报告 PDF](report/数字图像处理期末报告.pdf) · [照片来源](data/q3/SOURCES.md) · [主程序](q3_stitching/main.cpp) · [单元测试记录](results/q3/unit_tests.txt)

五张室内桌面照片来自本人同一拍摄序列，仓库内 `data/q3/view1.jpg`～`view5.jpg` 已按空间从左到右顺序命名，依次对应原始照片导出文件 6.jpg、4.jpg、5.jpg、7.jpg、8.jpg。由 1280×1706 等比缩至 750×1000（长边 1000），以第 3 帧为基准，输出画布 2922×1542。相邻投影的交并比为 33.03%～41.58%。SIFT 最大特征数 3000、对比度阈值 0.02，正式比值阈值 0.75，RANSAC 距离阈值 3 像素。

下表内点数与平均误差为**自写归一化 DLT + 自写 RANSAC** 结果（对应报告表 4-9 的 $r=0.75$ 列与表 4-10 自写列；OpenCV `findHomography` 对照见报告表 4-10 及 [homography_cv_compare.csv](results/q3/homography_cv_compare.csv)）：

| 图像对 | 粗匹配 | 精匹配（r=0.75） | 内点 | 内点率 | 平均误差（像素） |
|---|---:|---:|---:|---:|---:|
| 1 → 2 | 3000 | 224 | 96 | 42.86% | 0.4747 |
| 2 → 3 | 3001 | 549 | 374 | 68.12% | 0.4140 |
| 3 → 4 | 3001 | 229 | 66 | 28.82% | 0.6219 |
| 4 → 5 | 3000 | 495 | 443 | 89.49% | 0.6296 |

- 结果图与数据：[最终全景（报告图 4-30，OpenCV 单应 + 自写投影与动态选缝）](results/q3/details/cv_chain_seam.png) · [自写单应直接覆盖（图 4-26）](results/q3/panorama.png) · [羽化](results/q3/panorama_feather.png) · [动态选缝（自写单应）](results/q3/panorama_seam.png) · [关键点](results/q3/keypoints.png) · [粗精匹配](results/q3/matches_compare.png) · [单应与内点](results/q3/homography_pairs.csv) · [抗粗差](results/q3/ransac_vs_ls.png) · [双线性插值对照](results/q3/warp_self_vs_cv.png) · [调参记录](results/q3/trials/)

### 进阶加分项对应位置（便于核查）

- **Canny 亚像素线性插值非极大值抑制**：代码在 `q2_edge/core/canny.cpp`（`nonMaxSuppression` 插值分支），对比图与定量指标见 `results/q2_1/`（四方向 vs 插值）、报告 2.2.1 与 4.2.1（图 4-9、图 4-10 及局部放大对比）。
- **自实现归一化 DLT + RANSAC**：代码在 `q3_stitching/core/homography.cpp`（`solveDLTNormalized` 含坐标归一化与 LM 精修、`estimateRansacSelf` 迭代估计框架），不调用 `findHomography` 生成自写结果，与 OpenCV 的内点数、平均重投影误差及拼接对比见报告表 4-10、表 4-11、表 4-13 与 `results/q3/homography_self_vs_cv_panorama.png`。
- **自实现逆向映射双线性插值透视变换与重叠区融合**：代码在 `q3_stitching/core/warp.cpp`（`warpBilinear` 逆向双线性投影，以及羽化与动态选缝 `seamComposite`），与 `warpPerspective` 的对比见报告表 4-13（MAE/PSNR）及 `results/q3/warp_self_vs_cv.png`。

---

## 六、参考资料与工具使用说明

- **教材、课件与公开文献**：
  - 张绍明《数字图像处理》课程第 4、8 讲等课程课件与[期末大作业题目与统一测试图像](https://github.com/zhangshaoming-tongji/DIP/tree/main/exam)；
  - Gonzalez, R. C., Woods, R. E. *Digital Image Processing*, 4th ed., Pearson, 2018（第 3、4 章）；
  - Canny, J. F. (1986), *A Computational Approach to Edge Detection*, IEEE TPAMI；Lowe, D. G. (2004), *Distinctive Image Features from Scale-Invariant Keypoints*, IJCV；Fischler, M. A., Bolles, R. C. (1981), *Random Sample Consensus*, CACM；
  - OpenCV 4.13 官方接口文档（`cv::Mat`、`cv::dft`/`cv::idft`、`cv::copyMakeBorder`、`cv::Canny`、`cv::SIFT`、`cv::findHomography`、`cv::warpPerspective`、`cv::distanceTransform`、`cv::connectedComponentsWithStats` 等）。
- **开源代码参考**：未整体照搬开源项目代码。课程官方仓库 `https://github.com/zhangshaoming-tongji/DIP` 提供了题面、统一测试图像以及课堂示例中的高斯核构造等基础写法参考；自实现模块（二维直接/可分离卷积、中心化与幅相重建、频域防混叠卷积、Canny 五步与亚像素 NMS 及八邻域 BFS、LoG 核与自写过零点、归一化 DLT 与自写 RANSAC、逆向映射双线性透视投影与接缝处理）均在本仓库 C++ 源文件中编写，仅调用题面允许的 OpenCV 基础接口及指定对照组的官方接口（`cv::Canny`、`cv::findHomography`、`cv::warpPerspective` 作对照，`cv::dft`/`cv::idft` 作频域变换本体，`cv::SIFT` 作特征提取）。
- **人工智能辅助工具使用说明**：本作业开发过程使用了 Claude（Anthropic）与 Codex（OpenAI），详细分工与下述报告末尾《参考资料与工具使用说明》一致：
  - **Claude**：协助编写第一题 1.2 频域处理与频域卷积拓展、第二题 2.2 多算子指标统计与 2.3 含噪批量实验以及第三题单应与拼接试验的部分辅助代码初稿与报错调试，辅助编写部分绘图排版脚本；在本人编写 Canny 边缘检测与 SIFT 匹配函数时提供报错排查、边界条件与数据核对等调试建议；核对像素与 CSV 数据，绘制代码流程图，并整理三题报告初稿。
  - **Codex**：辅助修复批处理构建与运行调度、掩码与数据导出、动态选缝代码与验证，补充部分单元测试、输出检查脚本与 `CODE_GUIDE.md`，并在报告整理阶段协助核对数字、补充实验说明与排版检查。
  - **交叉复核工具**：另用 Python 3.12（NumPy 2.3）交叉复核第二题窗框局部的梯度、连通路径、线宽和交并比；仓库交付与正式复现全部为纯 C++，不依赖 Python。
- **本人独立完成与核验的内容**：三道题的整体实验思路、参数对比方案与结果分析判断由本人主导，代码的模块划分与文件分配（各模块、各函数放在哪个源文件中）全部由本人决定；本人编写的内容包括第一题 1.1 的核心卷积函数、Canny 边缘检测的实现以及第三题 SIFT 匹配的几个函数；第三题五张桌面照片由本人拍摄，照片左右相邻顺序（对应原导出编号 6、4、5、7、8）由本人对照场景核对调整；关键实验参数由本人试跑对比后选定（如比值阈值 0.75、SIFT 对比度阈值 0.02、含噪平滑尺度与双阈值、第三题中间帧基准及最终采用 OpenCV 单应配合自写投影和动态选缝的全景方案），全部实验由本人运行并核对结果图与数据表，报告文字经本人阅读修改与确认。
