"""範例 002：陣列屬性（Array Attributes）。

學習目標：
- 掌握檢查 `ndarray` 結構與記憶體資訊的常用屬性。
- 區分 `shape`、`ndim`、`size`、`dtype`、`itemsize`、`nbytes`。

重點觀念：
- `nbytes == size * itemsize`，代表陣列資料本體佔用的位元組數。
- 在進行矩陣運算或除錯時，優先檢查 `shape` 與 `dtype` 是最重要的習慣。
"""

import numpy as np


def inspect_array(name: str, arr: np.ndarray) -> None:
    """印出陣列的各項核心屬性。"""
    print(f"=== {name} ===")
    print(arr)
    print(f"  ndim     (維度數)      : {arr.ndim}")
    print(f"  shape    (各軸長度)    : {arr.shape}")
    print(f"  size     (總元素個數)  : {arr.size}")
    print(f"  dtype    (資料型別)    : {arr.dtype}")
    print(f"  itemsize (單元素位元組): {arr.itemsize} bytes")
    print(f"  nbytes   (總記憶體大小): {arr.nbytes} bytes")
    print(f"  驗證 size * itemsize   : {arr.size * arr.itemsize} bytes\n")


def main() -> None:
    # 1. 預設整數型別 (通常為 int64，每個元素 8 bytes)
    a = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    inspect_array("2D 整數陣列 (int64)", a)

    # 2. 指定單精度浮點數 float32 (每個元素 4 bytes，節省一半記憶體)
    b = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], dtype=np.float32)
    inspect_array("3D 浮點數陣列 (float32)", b)

    # 3. 零維純量陣列 (0D scalar array)
    scalar = np.array(42)
    inspect_array("0D 純量陣列", scalar)


if __name__ == "__main__":
    main()
