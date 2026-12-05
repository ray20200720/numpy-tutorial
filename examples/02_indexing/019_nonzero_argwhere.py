"""範例 019：尋找非零元素與符合條件的座標（nonzero、argwhere、flatnonzero）。

學習目標：
- 使用 `np.nonzero`、`np.argwhere`、`np.flatnonzero` 找出非零或符合條件的位置。
- 比較三者回傳格式的不同與適用場景。

重點觀念：
- `np.nonzero(a)` 回傳各維度索引陣列組成的 tuple，可直接拿來索引原陣列 `a[np.nonzero(a)]`。
- `np.argwhere(a)` 回傳形狀為 `(N, ndim)` 的座標陣列，每一列代表一個元素的完整座標，閱讀直覺。
- `np.flatnonzero(a)` 回傳展平後（1D）的非零索引。
"""

import numpy as np


def main() -> None:
    grid = np.array([
        [0, 5, 0],
        [3, 0, 8],
        [0, 0, 2],
    ])
    print("原始 3x3 陣列：\n", grid, "\n")

    # 1. np.nonzero：回傳 (row_indices, col_indices) tuple
    nz = np.nonzero(grid)
    print("np.nonzero(grid) 回傳的索引 tuple：", nz)
    print("直接索引取出非零元素              ：", grid[nz], "\n")

    # 2. np.argwhere：回傳每一列為 (row, col) 的 2D 座標陣列
    coords = np.argwhere(grid > 3)
    print("np.argwhere(grid > 3)（符合條件的座標）：")
    print(coords, "\n")

    # 3. np.flatnonzero：展平後的一維索引
    flat_idx = np.flatnonzero(grid)
    print("np.flatnonzero(grid)（展平後索引）：", flat_idx)
    print("透過 grid.ravel()[flat_idx] 取值  ：", grid.ravel()[flat_idx])


if __name__ == "__main__":
    main()
