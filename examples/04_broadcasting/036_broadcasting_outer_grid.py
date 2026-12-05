"""範例 036：利用廣播建立九九乘法表與兩點距離矩陣

學習目標：
- 運用 `(N, 1)` 與 `(1, M)` 的外積式廣播快速生成二維表格。
- 實作完全向量化的成對歐幾里得距離矩陣（Pairwise Distance Matrix）。

重點觀念：
- 將一維陣列透過 `[:, None]` 與 `[None, :]` 展開，能取代雙層巢狀迴圈完成成對運算。
- 對於形狀 `(N, D)` 的點集合，`pts[:, None, :] - pts[None, :, :]` 會廣播成 `(N, N, D)` 的差值張量。
"""

import numpy as np


def main() -> None:
    # 1. 一行建立九九乘法表
    nums = np.arange(1, 10)
    mul_table = nums[:, np.newaxis] * nums[np.newaxis, :]  # (9, 1) * (1, 9) -> (9, 9)
    print("九九乘法表 (9x9):\n", mul_table)

    # 2. 計算 2D 平面上 4 個點的成對歐幾里得距離矩陣
    points = np.array(
        [
            [0.0, 0.0],
            [3.0, 0.0],
            [0.0, 4.0],
            [3.0, 4.0],
        ]
    )
    print("\n點座標 (4x2):\n", points)

    # diff 形狀為 (4, 4, 2)，diff[i, j] = points[i] - points[j]
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))

    print("\n成對歐幾里得距離矩陣 (4x4):\n", np.round(dist_matrix, 4))
    print("距離矩陣是否對稱:", np.allclose(dist_matrix, dist_matrix.T))


if __name__ == "__main__":
    main()
