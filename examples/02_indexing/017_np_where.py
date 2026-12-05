"""範例 017：使用 np.where 進行條件選取、替換與取得索引。

學習目標：
- 學會 `np.where(condition, x, y)` 的向量化三元運算用法。
- 了解單參數 `np.where(condition)` 回傳符合條件索引元組（tuple）的行為。

重點觀念：
- `np.where(cond, x, y)` 相當於向量化的 `x if cond else y`，效能遠勝 Python 迴圈。
- 只傳入一個條件參數時，`np.where(cond)` 等價於 `np.nonzero(cond)`。
"""

import numpy as np


def main() -> None:
    scores = np.array([45, 78, 92, 55, 60, 83])
    print("原始分數：", scores)

    # 1. 三參數用法：條件成立選 x，否則選 y
    labels = np.where(scores >= 60, "及格", "不及格")
    print("及格判定：", labels)

    # 2. 數值條件替換：未滿 60 分者統一調為 60 分，其餘維持原分數
    adjusted = np.where(scores < 60, 60, scores)
    print("保底 60 分：", adjusted, "\n")

    # 3. 二維陣列上的條件運算：正數取平方，負數歸零
    mat = np.array([[-3, 2, -1], [4, -5, 6]])
    transformed = np.where(mat > 0, mat ** 2, 0)
    print("原始矩陣：\n", mat)
    print("正數平方、負數歸零：\n", transformed, "\n")

    # 4. 單參數用法：取得符合條件的元素索引（回傳各軸索引組成的 tuple）
    row_idx, col_idx = np.where(mat > 0)
    print(f"mat > 0 的列索引：{row_idx}，欄索引：{col_idx}")
    print(f"對應元素值      ：{mat[row_idx, col_idx]}")


if __name__ == "__main__":
    main()
