"""範例 006：單位矩陣與對角矩陣（eye、identity、diag、tri）。

學習目標：
- 建立單位矩陣、偏移對角矩陣與三角矩陣。
- 使用 `np.diag` 建立對角矩陣或擷取既有矩陣的對角線。

重點觀念：
- `np.identity(n)` 只建立 `n x n` 方陣；`np.eye(N, M, k)` 支援非方陣與對角線偏移量 `k`。
- `np.diag(v)` 的行為取決於輸入維度：輸入 1D 建立對角矩陣，輸入 2D 則擷取對角元素。
"""

import numpy as np


def main() -> None:
    # 1. np.identity：標準 n x n 單位矩陣
    ident = np.identity(3, dtype=np.int64)
    print("np.identity(3)：")
    print(ident, "\n")

    # 2. np.eye：支援矩形與對角線偏移 k（k>0 往上偏，k<0 往下偏）
    eye_shift = np.eye(3, 4, k=1, dtype=np.int64)
    print("np.eye(3, 4, k=1)（3x4，主對角線向上偏移 1）：")
    print(eye_shift, "\n")

    # 3. np.diag：1D -> 建立對角矩陣
    diag_mat = np.diag([10, 20, 30])
    print("np.diag([10, 20, 30])（建立對角矩陣）：")
    print(diag_mat, "\n")

    # 4. np.diag：2D -> 擷取對角線元素
    mat = np.arange(1, 10).reshape(3, 3)
    print("原始 3x3 矩陣：")
    print(mat)
    print("主對角線 (k=0) :", np.diag(mat))
    print("上對角線 (k=1) :", np.diag(mat, k=1))
    print("下對角線 (k=-1):", np.diag(mat, k=-1), "\n")

    # 5. np.tri：建立下三角為 1 的矩陣
    lower_tri = np.tri(3, 3, k=0, dtype=np.int64)
    print("np.tri(3, 3, k=0)（下三角矩陣）：")
    print(lower_tri)


if __name__ == "__main__":
    main()
