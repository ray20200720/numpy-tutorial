"""範例 010：淺拷貝（View）與深拷貝（Copy）及 np.shares_memory。

學習目標：
- 區分切片產生的檢視（view）與 `.copy()` 產生的獨立副本（copy）。
- 使用 `np.shares_memory()` 與 `.base` 屬性確認兩個陣列是否共用記憶體。

重點觀念：
- NumPy 基本切片回傳的是 view，修改切片會同步改變原陣列。
- 若不希望影響原始資料，應明確呼叫 `.copy()` 建立深拷貝。
"""

import numpy as np


def main() -> None:
    original = np.array([10, 20, 30, 40, 50])
    print("原始陣列：", original)

    # 1. 基本切片會回傳 View（共用同一塊底層記憶體）
    view_arr = original[1:4]
    print(f"\n切片 view_arr：{view_arr}")
    print(f"是否共用記憶體 (np.shares_memory)：{np.shares_memory(original, view_arr)}")
    print(f"view_arr.base is original        ：{view_arr.base is original}")

    # 修改 view 會同步影響 original
    view_arr[0] = 999
    print("修改 view_arr[0] = 999 後：")
    print("  view_arr :", view_arr)
    print("  original :", original)

    # 2. 使用 .copy() 建立獨立副本（Copy）
    copy_arr = original[1:4].copy()
    print(f"\n副本 copy_arr：{copy_arr}")
    print(f"是否共用記憶體 (np.shares_memory)：{np.shares_memory(original, copy_arr)}")
    print(f"copy_arr.base                    ：{copy_arr.base}")

    # 修改 copy 不會影響 original
    copy_arr[0] = -1
    print("修改 copy_arr[0] = -1 後：")
    print("  copy_arr :", copy_arr)
    print("  original :", original)


if __name__ == "__main__":
    main()
