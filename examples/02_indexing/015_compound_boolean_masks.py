"""範例 015：複合條件篩選（&、|、~）與括號重要性。

學習目標：
- 使用位元邏輯運算子 `&`（AND）、`|`（OR）、`~`（NOT）組合多個布林條件。
- 理解為何不能使用 Python 的 `and`、`or`、`not`，以及括號的必要性。

重點觀念：
- 在 Python 中 `&`、`|` 的運算子優先權高於比較運算子（`>`、`<`、`==`），因此每個條件都必須加上括號 `(...)`。
- 對陣列使用 `and`/`or` 會觸發 `ValueError`（真值不明確）。
"""

import numpy as np


def main() -> None:
    data = np.array([5, 12, 18, 25, 33, 40, 52, 67, 80])
    print("原始資料：", data, "\n")

    # 1. AND (&)：篩選介於 20 到 60 之間的元素
    mask_and = (data >= 20) & (data <= 60)
    print("介於 20~60 ((data >= 20) & (data <= 60))：", data[mask_and])

    # 2. OR (|)：篩選小於 15 或大於 65 的元素
    mask_or = (data < 15) | (data > 65)
    print("小於 15 或大於 65                       ：", data[mask_or])

    # 3. NOT (~)：反轉條件，篩選「不是 5 的倍數」
    mask_not = ~(data % 5 == 0)
    print("非 5 的倍數 (~(data % 5 == 0))          ：", data[mask_not], "\n")

    # 4. 綜合應用：篩選偶數且大於 20
    mask_even_gt20 = (data % 2 == 0) & (data > 20)
    print("偶數且大於 20                           ：", data[mask_even_gt20])

    # 5. 示範使用 Python 關鍵字 and 時會發生的錯誤
    try:
        _ = (data >= 20) and (data <= 60)  # noqa: SIM223
    except ValueError as err:
        print(f"\n使用 Python 'and' 引起的錯誤：{err}")


if __name__ == "__main__":
    main()
