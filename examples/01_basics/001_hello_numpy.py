"""範例 001：認識 NumPy 與建立第一個 ndarray。

學習目標：
- 了解如何匯入 NumPy 並查看目前版本。
- 使用 `np.array()` 從 Python list 建立 1D、2D、3D 陣列。

重點觀念：
- NumPy 的核心資料結構是 `ndarray`（N-dimensional array）。
- 同一個 `ndarray` 中的所有元素必須具有相同的資料型別（homogeneous）。
"""

import numpy as np


def main() -> None:
    print(f"目前使用的 NumPy 版本：{np.__version__}\n")

    # 1. 建立一維陣列 (1D array，可視為向量)
    arr_1d = np.array([10, 20, 30, 40, 50])
    print("一維陣列 (1D)：")
    print(arr_1d)
    print(f"型別：{type(arr_1d)}，形狀：{arr_1d.shape}\n")

    # 2. 建立二維陣列 (2D array，可視為矩陣 / 表格)
    arr_2d = np.array([
        [1, 2, 3],
        [4, 5, 6],
    ])
    print("二維陣列 (2D)：")
    print(arr_2d)
    print(f"形狀：{arr_2d.shape}（2 列 3 欄）\n")

    # 3. 建立三維陣列 (3D array，可視為張量 / 多張矩陣堆疊)
    arr_3d = np.array([
        [[1, 2], [3, 4]],
        [[5, 6], [7, 8]],
    ])
    print("三維陣列 (3D)：")
    print(arr_3d)
    print(f"形狀：{arr_3d.shape}（2 個 2x2 矩陣）\n")

    # 4. 混合型別時 NumPy 會自動向上轉型（例如 int + float -> float64）
    mixed = np.array([1, 2.5, 3])
    print(f"混合 int 與 float 的結果：{mixed}，dtype={mixed.dtype}")


if __name__ == "__main__":
    main()
