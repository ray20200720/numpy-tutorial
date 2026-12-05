"""範例 027：分割陣列（split、array_split、hsplit、vsplit）。

學習目標：
- 使用 `np.split` 依等分或指定切點分割陣列。
- 使用 `np.array_split` 處理無法整除的不均等分割。
- 使用 `np.vsplit` 與 `np.hsplit` 針對二維陣列進行上下或左右分割。

重點觀念：
- 當陣列長度無法被等分數整除時，`np.split` 會拋出 `ValueError`，此時應改用 `np.array_split`。
- 分割後的每個子陣列皆為原陣列的 **view**。
"""

import numpy as np


def main() -> None:
    arr = np.arange(10)
    print("原始 1D 陣列：", arr, "\n")

    # 1. np.split：等分或依指定切點分割
    equal_parts = np.split(arr, 2)
    custom_parts = np.split(arr, [3, 7])  # 切成 [:3], [3:7], [7:]
    print("np.split(arr, 2)      ：", [p.tolist() for p in equal_parts])
    print("np.split(arr, [3, 7]) ：", [p.tolist() for p in custom_parts], "\n")

    # 2. np.array_split：允許無法整除（10 個元素切成 3 份 -> 長度 4, 3, 3）
    uneven_parts = np.array_split(arr, 3)
    print("np.array_split(arr, 3)：", [p.tolist() for p in uneven_parts], "\n")

    # 3. vsplit（垂直切列）與 hsplit（水平切欄）
    mat = np.arange(1, 17).reshape(4, 4)
    print("原始 4x4 矩陣：\n", mat)

    top, bottom = np.vsplit(mat, 2)
    print("\nvsplit 上半部：\n", top)
    print("vsplit 下半部：\n", bottom)

    left, right = np.hsplit(mat, 2)
    print("\nhsplit 左半部：\n", left)
    print("hsplit 右半部：\n", right)


if __name__ == "__main__":
    main()
