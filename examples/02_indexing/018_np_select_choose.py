"""範例 018：多重條件分支 np.select 與 np.piecewise。

學習目標：
- 使用 `np.select` 處理多個互斥或有優先順序的條件分支（類似 if-elif-else）。
- 使用 `np.piecewise` 實作分段數學函數。

重點觀念：
- 當條件超過兩個時，`np.select` 比巢狀 `np.where` 更清晰易讀。
- `np.select` 會依 `condlist` 順序比對，命中第一個為 True 的條件即採用對應值，否則使用 `default`。
"""

import numpy as np


def main() -> None:
    # 1. np.select：依分數區間評定等第
    scores = np.array([95, 82, 74, 61, 48, 88])
    conditions = [
        scores >= 90,
        scores >= 80,
        scores >= 70,
        scores >= 60,
    ]
    choices = ["A", "B", "C", "D"]
    grades = np.select(conditions, choices, default="F")

    print("分數：", scores)
    print("等第：", grades, "\n")

    # 2. np.piecewise：定義分段函數
    #    x < 0        -> 0
    #    0 <= x < 2   -> x
    #    x >= 2       -> x^2
    x = np.array([-2.0, -0.5, 0.0, 1.5, 2.0, 3.0])
    y = np.piecewise(
        x,
        condlist=[x < 0, (x >= 0) & (x < 2), x >= 2],
        funclist=[0.0, lambda v: v, lambda v: v ** 2],
    )
    print("分段函數輸入 x：", x)
    print("分段函數輸出 y：", y)


if __name__ == "__main__":
    main()
