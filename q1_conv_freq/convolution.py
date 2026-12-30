"""1.1 参考实现。灰度图，奇数尺寸核，计算过程保留 float64。"""
import numpy as np


def gaussian(k):
    if k < 3 or k % 2 == 0:
        raise ValueError("高斯核边长须为不小于 3 的奇数")
    sigma = (k - 1) / 6
    x = np.arange(k) - k // 2
    g = np.exp(-x**2 / (2 * sigma**2))
    g /= g.sum()
    return g, np.outer(g, g)


# 卷积会翻转核，因此向右或向下变亮对应正响应。
SMOOTH = np.array([1., 2., 1.])
DIFF = np.array([1., 0., -1.])


def direct(image, kernel, mode):
    """按核位置累加。每个切片同时取出所有输出像素的同一个邻居。"""
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    h, w = image.shape
    rows, cols = kernel.shape
    if rows % 2 == 0 or cols % 2 == 0:
        raise ValueError("核的行列数都必须是奇数")
    padded = np.pad(image, ((rows//2, rows//2), (cols//2, cols//2)), mode)
    result = np.zeros_like(image)
    for i in range(rows):
        for j in range(cols):
            weight = kernel[rows-1-i, cols-1-j]
            result += weight * padded[i:i+h, j:j+w]
    return result


def separable(image, vertical, horizontal, mode):
    """先沿行，再沿列，各做一次一维卷积。"""
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    if len(horizontal) % 2 == 0 or len(vertical) % 2 == 0:
        raise ValueError("两个向量的长度都必须是奇数")
    rx, ry = len(horizontal)//2, len(vertical)//2
    padded = np.pad(image, ((0, 0), (rx, rx)), mode)
    temp = np.zeros_like(image)
    for j, weight in enumerate(horizontal[::-1]):
        temp += weight * padded[:, j:j+w]

    padded = np.pad(temp, ((ry, ry), (0, 0)), mode)
    result = np.zeros_like(image)
    for i, weight in enumerate(vertical[::-1]):
        result += weight * padded[i:i+h, :]
    return result
