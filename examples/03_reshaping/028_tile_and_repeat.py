"""範例 028：重複陣列元素（tile 與 repeat 比較）。

學習目標：
- 分辨 `np.tile`（整體鋪磚式重複）與 `np.repeat`（逐元素重複）的行為差異。
- 學會沿指定軸重複二維陣列的列或欄。

重點觀念：
- `tile([1, 2], 3)` -> `[1, 2, 1, 2, 1, 2]`（把整個陣列當磁磚重複貼上）。
- `repeat([1, 2], 3)` -> `[1, 1, 1, 2, 2, 2]`（把每個元素各自重複 N 次）。
"""

import numpy as np


def main() -> None:
    arr = np.array([1, 2, 3])
    print("原始一維陣列：", arr)
    print("np.tile(arr, 3)         ：", np.tile(arr, 3))
    print("np.repeat(arr, 3)       ：", np.repeat(arr, 3))
    # repeat 還可為每個元素指定不同的重複次數
    print("np.repeat(arr, [1,2,3]) ：", np.repeat(arr, [1, 2, 3]), "\n")

    # 二維陣列比較
    mat = np.array([[1, 2], [3, 4]])
    print("原始 2x2 矩陣：\n", mat, "\n")

    # tile(mat, (2, 3))：垂直重複 2 次、水平重複 3 次
    print("np.tile(mat, (2, 3))（鋪磚 2x3 塊）：\n", np.tile(mat, (2, 3)), "\n")

    # repeat 沿指定軸逐列或逐欄重複
    print("np.repeat(mat, 2, axis=0)（每列重複 2 次）：\n", np.repeat(mat, 2, axis=0), "\n")
    print("np.repeat(mat, 2, axis=1)（每欄重複 2 次）：\n", np.repeat(mat, 2, axis=1))


if __name__ == "__main__":
    main()
