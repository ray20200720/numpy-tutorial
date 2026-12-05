"""範例 083：滑動視窗 (`sliding_window_view`) 實現 1D 移動平均與 2D 區塊視圖

學習目標：
- 學會使用 `np.lib.stride_tricks.sliding_window_view` 建立安全的滑動視窗視圖。
- 應用 1D 滑動視窗計算向量化的移動平均（Moving Average）與滾動統計。
- 應用 2D 滑動視窗提取影像或矩陣的局部區塊（patches），為捲積或池化打下基礎。

重點觀念：
- `sliding_window_view` 是透過調整 `shape` 與 `strides` 建立的唯讀零拷貝視圖，不會浪費記憶體複製重疊資料。
- 相比低階且危險的 `as_strided`，`sliding_window_view` 會自動檢查邊界並防止越界存取。
- 對於長度 N、視窗大小 W 的 1D 陣列，輸出形狀為 `(N - W + 1, W)`。
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def main() -> None:
    print("=== 1D 滑動視窗：移動平均與滾動統計 ===")
    prices = np.array([100.0, 102.0, 101.0, 105.0, 110.0, 108.0, 112.0, 115.0])
    window_size = 3

    windows_1d = sliding_window_view(prices, window_shape=window_size)
    print("原始數列:", prices)
    print(f"視窗大小={window_size}, 視圖形狀={windows_1d.shape}, 共享記憶體={np.shares_memory(prices, windows_1d)}")
    print(f"是否可寫入 (WRITEABLE): {windows_1d.flags['WRITEABLE']} (預設唯讀以確保安全)")
    print("滑動視窗內容:\n", windows_1d)

    moving_avg = windows_1d.mean(axis=-1)
    moving_max = windows_1d.max(axis=-1)
    print("3 日移動平均:", np.round(moving_avg, 2))
    print("3 日滾動最高:", moving_max)

    print("\n=== 2D 滑動視窗：影像區塊 (Patches) 提取 ===")
    grid = np.arange(1, 17).reshape(4, 4)
    print("原始 4x4 矩陣:\n", grid)

    patches = sliding_window_view(grid, window_shape=(2, 2))
    print(f"2x2 滑動區塊視圖形狀: {patches.shape} (共 3x3 個 2x2 區塊)")
    print("左上角區塊 patches[0, 0]:\n", patches[0, 0])
    print("右下角區塊 patches[2, 2]:\n", patches[2, 2])

    # 利用 2D 滑動視窗實現 2x2 最大池化 (步長為 2，不重疊)
    non_overlapping = patches[::2, ::2]
    max_pooled = non_overlapping.max(axis=(-2, -1))
    print("\n不重疊 2x2 最大池化 (Max Pooling, stride=2) 結果:\n", max_pooled)

    # 利用 2D 滑動視窗實現 2x2 局部平均
    local_mean = patches.mean(axis=(-2, -1))
    print("\n步長為 1 的 2x2 局部平均 (3x3):\n", local_mean)


if __name__ == "__main__":
    main()
