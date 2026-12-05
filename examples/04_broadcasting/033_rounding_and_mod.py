"""範例 033：四捨五入、取整與餘數 (`round`, `floor`, `ceil`, `trunc`, `divmod`)

學習目標：
- 區分 `round`、`floor`、`ceil`、`trunc` 與 `rint` 在正數與負數上的差異。
- 使用 `np.divmod` 與 `np.modf` 同時取得商數/餘數或小數/整數部分。

重點觀念：
- `np.round` 採用「銀行家捨入法」（round half to even），例如 2.5 與 1.5 都會捨入到偶數 2。
- `floor` 往負無窮取整，`ceil` 往正無窮取整，`trunc` 則是往 0 截斷小數部分。
"""

import numpy as np


def main() -> None:
    vals = np.array([-2.7, -2.5, -1.5, -0.3, 0.3, 1.5, 2.5, 2.7])
    print("原始數值:", vals)
    print("round (銀行家捨入):", np.round(vals))
    print("floor (向下取整)  :", np.floor(vals))
    print("ceil  (向上取整)  :", np.ceil(vals))
    print("trunc (向零截斷)  :", np.trunc(vals))

    # 指定小數位數四捨五入（支援負數 decimals 代表十位、百位）
    prices = np.array([123.456, 789.012, 45.678])
    print("\n--- 指定小數位數 ---")
    print("原始價格:", prices)
    print("保留 2 位小數:", np.round(prices, decimals=2))
    print("捨入到十位數 :", np.round(prices, decimals=-1))

    # divmod：同時計算商與餘數
    print("\n--- divmod 與 modf ---")
    minutes = np.array([45, 90, 135, 200])
    hours, rem_mins = np.divmod(minutes, 60)
    print("總分鐘:", minutes)
    print("小時  :", hours)
    print("剩餘分:", rem_mins)

    # modf：拆解小數部分與整數部分
    frac_part, int_part = np.modf(np.array([-3.75, 2.25]))
    print("modf 小數部分:", frac_part, "整數部分:", int_part)


if __name__ == "__main__":
    main()
