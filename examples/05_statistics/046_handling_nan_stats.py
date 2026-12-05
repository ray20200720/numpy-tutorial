"""範例 046：處理缺失值 NaN 的統計函式 (`nansum`, `nanmean`, `nanstd`, `nanmedian`, 用平均填補 NaN)

學習目標：
- 了解一般統計函式遇到 `np.nan` 時會被「污染」而回傳 `nan`。
- 使用 `nan*` 系列函式忽略缺失值，並實作以各欄平均值填補（Mean Imputation）缺失值。

重點觀念：
- NumPy 提供 `nansum`, `nanmean`, `nanstd`, `nanmedian`, `nanmin`, `nanmax`, `nanpercentile` 等忽略 NaN 的統計函式。
- 結合 `np.isnan`、`np.where` 與廣播，可一行完成二維資料表的欄位均值填補。
"""

import numpy as np


def main() -> None:
    # 模擬感測器讀數（含缺失值 np.nan）
    data = np.array(
        [
            [20.0, 100.0, 5.2],
            [22.0, np.nan, 5.8],
            [np.nan, 110.0, 5.5],
            [24.0, 105.0, np.nan],
        ]
    )
    print("原始資料（含 NaN）:\n", data)

    # 一般統計函式 vs nan* 系列函式
    print("\n--- 一般統計 vs 忽略 NaN 統計 ---")
    print("np.mean(data)     :", np.mean(data), "(只要有任一 NaN 即為 NaN)")
    print("np.nansum(data)   :", np.nansum(data))
    print("np.nanmean(data)  :", round(float(np.nanmean(data)), 4))
    print("np.nanmedian(data):", np.nanmedian(data))
    print("np.nanstd(data)   :", round(float(np.nanstd(data)), 4))

    # 計算各欄平均並填補該欄的缺失值
    print("\n--- 以各欄平均填補 NaN (Mean Imputation) ---")
    col_means = np.nanmean(data, axis=0)
    print("各欄平均值:", np.round(col_means, 2))

    # 利用 np.where 與廣播：若為 NaN 則取 col_means，否則保留原值
    filled = np.where(np.isnan(data), col_means, data)
    print("填補後資料:\n", np.round(filled, 2))
    print("填補後是否還有 NaN:", np.isnan(filled).any())


if __name__ == "__main__":
    main()
