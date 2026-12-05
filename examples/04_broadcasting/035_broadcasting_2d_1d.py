"""範例 035：二維與一維陣列的廣播實戰（特徵 Z-score 標準化與 Min-Max 正規化）

學習目標：
- 將廣播機制應用於機器學習常見的特徵縮放（Feature Scaling）。
- 結合 `axis=0` 聚合運算與廣播，一次完成整個資料表的標準化與正規化。

重點觀念：
- 假設資料矩陣 `X` 形狀為 `(樣本數, 特徵數)`，對每個特徵（欄）計算統計量時使用 `axis=0`。
- 統計結果形狀為 `(特徵數,)`，與 `(樣本數, 特徵數)` 天然相容，可直接進行向量化減法與除法。
"""

import numpy as np


def main() -> None:
    # 5 筆樣本，3 個不同尺度的特徵：[年齡, 年薪(萬), 信用分數]
    X = np.array(
        [
            [25, 60, 680],
            [32, 95, 720],
            [45, 150, 790],
            [29, 80, 700],
            [52, 180, 810],
        ],
        dtype=np.float64,
    )
    print("原始特徵矩陣 X (5x3):\n", X)

    # 1. Z-score 標準化：(X - mean) / std
    mean = X.mean(axis=0)  # shape (3,)
    std = X.std(axis=0)    # shape (3,)
    X_zscore = (X - mean) / std

    print("\n各特徵平均:", np.round(mean, 2))
    print("各特徵標準差:", np.round(std, 2))
    print("Z-score 標準化結果:\n", np.round(X_zscore, 4))
    print("驗證標準化後平均:", np.round(X_zscore.mean(axis=0), 6))
    print("驗證標準化後標準差:", np.round(X_zscore.std(axis=0), 6))

    # 2. Min-Max 正規化：(X - min) / (max - min) -> 縮放至 [0, 1]
    x_min = X.min(axis=0)
    x_max = X.max(axis=0)
    X_minmax = (X - x_min) / (x_max - x_min)
    print("\nMin-Max 正規化結果 [0, 1]:\n", np.round(X_minmax, 4))


if __name__ == "__main__":
    main()
