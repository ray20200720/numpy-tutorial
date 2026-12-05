"""範例 037：ufunc 進階方法：`reduce`, `accumulate`, `reduceat`, `outer`

學習目標：
- 了解二元 ufunc（如 `np.add`、`np.multiply`、`np.maximum`）內建的四個進階方法。
- 學會用 `reduceat` 進行分段聚合，以及用 `outer` 產生外積表。

重點觀念：
- `reduce` 沿軸縮減為單一值；`accumulate` 保留每一步的中間累積結果。
- `reduceat` 依照給定的切片起點索引，對各區段分別執行 `reduce`。
- `outer` 對輸入陣列的所有元素對執行該 ufunc，輸出形狀為 `a.shape + b.shape`。
"""

import numpy as np


def main() -> None:
    arr = np.array([1, 2, 3, 4, 5])
    print("原始陣列:", arr)

    # 1. reduce：沿軸歸約
    print("\n--- reduce ---")
    print("np.add.reduce (總和):", np.add.reduce(arr))
    print("np.multiply.reduce (連乘):", np.multiply.reduce(arr))

    # 2. accumulate：累積運算
    print("\n--- accumulate ---")
    print("np.add.accumulate (累積和):", np.add.accumulate(arr))
    print("np.multiply.accumulate (階乘):", np.multiply.accumulate(arr))
    vals = np.array([3, 1, 4, 1, 5, 9, 2])
    print("np.maximum.accumulate (歷史新高):", np.maximum.accumulate(vals))

    # 3. reduceat：分段聚合（區段 [0:2], [2:5], [5:]）
    print("\n--- reduceat ---")
    data = np.array([10, 20, 1, 2, 3, 100, 200])
    indices = [0, 2, 5]
    print("資料:", data)
    print("分段起點:", indices)
    print("各段總和 np.add.reduceat:", np.add.reduceat(data, indices))

    # 4. outer：任意 ufunc 的外積運算
    print("\n--- outer ---")
    x = np.array([1, 2, 3])
    y = np.array([10, 20, 30])
    print("np.add.outer(x, y):\n", np.add.outer(x, y))
    print("np.power.outer([2, 3], [1, 2, 3]):\n", np.power.outer([2, 3], [1, 2, 3]))


if __name__ == "__main__":
    main()
