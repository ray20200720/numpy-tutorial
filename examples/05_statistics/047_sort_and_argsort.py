"""範例 047：排序與間接排序 (`sort`, `argsort`, 沿指定軸排序與降冪排序)

學習目標：
- 區分 `np.sort(a)`（回傳新陣列）與 `a.sort()`（原地排序）。
- 使用 `np.argsort` 取得排序索引以同步重排關聯資料，並掌握降冪與二維指定軸排序。

重點觀念：
- NumPy 的排序預設為升冪（ascending）；降冪排序通常透過 `[::-1]` 反轉或對數值取負號達成。
- `argsort` 回傳的是「排好序後的元素在原陣列中的索引」，非常適合依某欄位排序整張表格。
"""

import numpy as np


def main() -> None:
    arr = np.array([35, 12, 48, 21, 9])
    print("原始陣列:", arr)

    # 1. np.sort 回傳新陣列（不改變原陣列）
    asc = np.sort(arr)
    desc = asc[::-1]
    print("升冪排序 np.sort :", asc)
    print("降冪排序 [::-1]  :", desc)
    print("原陣列未被修改   :", arr)

    # 2. argsort：依成績由高到低同步排序學生姓名
    print("\n--- argsort 同步重排關聯陣列 ---")
    names = np.array(["小明", "小華", "小美", "阿強"])
    scores = np.array([78, 95, 86, 62])
    order = np.argsort(scores)[::-1]  # 降冪索引
    print("排名順序:", names[order])
    print("對應分數:", scores[order])

    # 3. 二維陣列沿 axis 排序，以及依特定欄位排序整列
    print("\n--- 二維陣列排序 ---")
    mat = np.array([[3, 1, 2], [9, 5, 7], [6, 8, 4]])
    print("原始矩陣:\n", mat)
    print("每列各自排序 (axis=1):\n", np.sort(mat, axis=1))
    print("每欄各自排序 (axis=0):\n", np.sort(mat, axis=0))

    # 依第 1 欄（索引 1）的大小重排整列
    row_order = np.argsort(mat[:, 1])
    print("依第 1 欄升冪重排整列:\n", mat[row_order])


if __name__ == "__main__":
    main()
