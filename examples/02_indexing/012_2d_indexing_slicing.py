"""範例 012：二維陣列的索引與切片。

學習目標：
- 使用 `arr[row, col]` 語法精準存取二維陣列元素、整列、整欄與子矩陣。
- 了解單一索引與切片在維度保留上的差異。

重點觀念：
- 在 NumPy 中，建議使用 `arr[r, c]` 而非 `arr[r][c]`，效能較佳且語意更清楚。
- 使用整數索引會降低維度（2D -> 1D）；使用切片（如 `1:2`）則保留原本維度（維持 2D）。
"""

import numpy as np


def main() -> None:
    mat = np.arange(1, 17).reshape(4, 4)
    print("原始 4x4 矩陣：")
    print(mat, "\n")

    # 1. 存取單一元素（第 1 列、第 2 欄，索引皆從 0 起算）
    print(f"單一元素 mat[1, 2]：{mat[1, 2]}\n")

    # 2. 擷取整列與整欄
    print(f"第 0 列 mat[0, :]    ：{mat[0, :]}（shape={mat[0, :].shape}）")
    print(f"第 2 欄 mat[:, 2]    ：{mat[:, 2]}（shape={mat[:, 2].shape}）")
    print(f"保留 2D mat[:, 2:3]  ：\n{mat[:, 2:3]}（shape={mat[:, 2:3].shape}）\n")

    # 3. 擷取子矩陣 (submatrix)：第 1~2 列、第 1~3 欄
    sub = mat[1:3, 1:4]
    print("子矩陣 mat[1:3, 1:4]：")
    print(sub, "\n")

    # 4. 搭配步長擷取偶數列、奇數欄
    stepped = mat[::2, 1::2]
    print("隔列隔欄 mat[::2, 1::2]：")
    print(stepped, "\n")

    # 5. 擷取外框或反轉列順序
    print("上下翻轉列順序 mat[::-1, :]：")
    print(mat[::-1, :])


if __name__ == "__main__":
    main()
