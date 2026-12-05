"""範例 092：用 `sliding_window_view` 與 `einsum` 手寫 2D 捲積濾波器（均值模糊與 Sobel 邊緣偵測）

學習目標：
- 學會結合 `np.pad`、`sliding_window_view` 與 `np.einsum` 實作無迴圈的向量化 2D 捲積（相關）運算。
- 理解均值模糊濾波器（Box Blur）與 Sobel 水平/垂直邊緣偵測濾波器的原理。
- 觀察合成幾何圖案經過平滑與邊緣偵測後的梯度強度變化。

重點觀念：
- 對輸入影像補邊（`np.pad(..., mode='edge')`）後，建立與濾波核同大小的滑動視窗 `(H, W, Kh, Kw)`。
- 使用 `np.einsum('ijmn,mn->ij', windows, kernel)` 即可一行完成所有像素的捲積內積運算。
- Sobel 算子分別計算水平梯度 Gx 與垂直梯度 Gy，邊緣強度為 `np.hypot(Gx, Gy)`。
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def convolve2d_same(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """使用 sliding_window_view 與 einsum 實作保持原尺寸的 2D 捲積。"""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    # 嚴格數學捲積需將 kernel 上下左右翻轉 180 度
    k_flipped = kernel[::-1, ::-1]
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    windows = sliding_window_view(padded, (kh, kw))
    return np.einsum("ijmn,mn->ij", windows, k_flipped)


def main() -> None:
    print("=== 純 NumPy 2D 捲積：均值模糊與 Sobel 邊緣偵測 ===")
    # 建立 9x9 合成影像：中間有一個明亮的 5x5 正方形
    image = np.zeros((9, 9), dtype=np.float64)
    image[2:7, 2:7] = 100.0
    print("原始 9x9 影像（中央為 5x5 亮方塊）:")
    print(image.astype(int))

    # 1. 3x3 均值模糊核 (Box Blur)
    box_kernel = np.ones((3, 3), dtype=np.float64) / 9.0
    blurred = convolve2d_same(image, box_kernel)
    print("\n1. 3x3 均值模糊結果（四捨五入至整數）:")
    print(np.rint(blurred).astype(int))

    # 2. Sobel 邊緣偵測核
    sobel_x = np.array(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        dtype=np.float64,
    )
    sobel_y = sobel_x.T

    gx = convolve2d_same(image, sobel_x)
    gy = convolve2d_same(image, sobel_y)
    magnitude = np.hypot(gx, gy)

    print("\n2. Sobel 邊緣梯度強度（四捨五入至整數）:")
    print(np.rint(magnitude).astype(int))

    # 驗證中心內部梯度為 0，邊緣處梯度明顯非零
    print(f"\n驗證：方塊正中心 (4, 4) 梯度={magnitude[4, 4]:.1f} (平坦區域)")
    print(f"驗證：方塊左邊界 (4, 2) 梯度={magnitude[4, 2]:.1f} (明顯邊緣)")


if __name__ == "__main__":
    main()
