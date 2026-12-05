"""範例 045：尋找極值索引 (`argmin`, `argmax`, `unravel_index` 轉換 2D 座標)

學習目標：
- 使用 `argmin` 與 `argmax` 取得一維與多維陣列中最小值與最大值的位置。
- 學會用 `np.unravel_index` 將展平（flat）索引轉換回多維座標 `(row, col)`。

重點觀念：
- 若有多個相同的極值，`argmin` / `argmax` 只會回傳「第一個出現」的索引。
- 當未指定 `axis` 時，多維陣列的 `argmax` 回傳的是展平後的一維索引，需搭配 `np.unravel_index(idx, arr.shape)` 還原座標。
"""

import numpy as np


def main() -> None:
    # 模擬一週每日最高氣溫
    days = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"]
    temps = np.array([26.5, 28.0, 31.2, 29.8, 24.3, 31.2, 27.1])

    max_idx = int(np.argmax(temps))
    min_idx = int(np.argmin(temps))
    print("每日氣溫:", temps)
    print(f"最高溫: {temps[max_idx]}°C ({days[max_idx]}，索引 {max_idx})")
    print(f"最低溫: {temps[min_idx]}°C ({days[min_idx]}，索引 {min_idx})")

    # 2D 矩陣的極值索引
    print("\n--- 二維矩陣極值與 unravel_index ---")
    grid = np.array(
        [
            [12, 45, 23, 18],
            [67, 34, 89, 51],
            [29, 72, 15, 40],
        ]
    )
    print("2D 矩陣 (3x4):\n", grid)

    # 全域最大值：先找 flat index 再轉 (row, col)
    flat_max_idx = int(np.argmax(grid))
    row, col = np.unravel_index(flat_max_idx, grid.shape)
    print(f"全域最大值展平索引: {flat_max_idx} -> 2D 座標: ({row}, {col}), 數值: {grid[row, col]}")

    # 沿特定軸找極值索引（常用於分類模型取最高機率的類別）
    print("每列最大值所在欄索引 (axis=1):", np.argmax(grid, axis=1))
    print("每欄最小值所在列索引 (axis=0):", np.argmin(grid, axis=0))


if __name__ == "__main__":
    main()
