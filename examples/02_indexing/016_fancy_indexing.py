"""範例 016：花式索引（Fancy Indexing）與整數陣列索引。

學習目標：
- 使用整數列表或整數陣列一次選取任意順序、甚至重複的元素。
- 掌握二維陣列中「配對索引 `arr[rows, cols]`」與「網格索引 `np.ix_`」的差異。

重點觀念：
- 花式索引永遠回傳 **copy**（獨立副本），而非 view。
- 結果陣列的形狀由「索引陣列的形狀」決定，而非原陣列形狀。
"""

import numpy as np


def main() -> None:
    arr = np.array([100, 200, 300, 400, 500, 600])
    print("原始一維陣列：", arr)

    # 1. 一維花式索引：可自訂順序與重複取值
    idx = [4, 1, 1, 0]
    picked = arr[idx]
    print(f"arr[{idx}] = {picked}")
    print(f"是否共用記憶體：{np.shares_memory(arr, picked)}\n")

    # 2. 索引陣列的形狀會決定輸出形狀
    idx_2d = np.array([[0, 2], [3, 5]])
    print("以 2x2 索引陣列取值：\n", arr[idx_2d], "\n")

    # 3. 二維配對索引：取得座標 (0, 1)、(1, 2)、(2, 0) 的元素
    mat = np.arange(1, 13).reshape(3, 4)
    print("原始 3x4 矩陣：\n", mat)
    rows = np.array([0, 1, 2])
    cols = np.array([1, 2, 0])
    print(f"\n配對索引 mat[rows, cols]（點對點取值）：{mat[rows, cols]}")

    # 4. 若要擷取特定列與特定欄組成的子矩陣，可使用 np.ix_
    sub = mat[np.ix_([0, 2], [1, 3])]
    print("\n使用 np.ix_([0, 2], [1, 3]) 擷取交集子矩陣：\n", sub)


if __name__ == "__main__":
    main()
