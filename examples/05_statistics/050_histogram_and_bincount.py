"""範例 050：直方圖統計、分箱與相關係數 (`histogram`, `bincount`, `digitize`, `corrcoef`, `cov`)

學習目標：
- 使用 `histogram`、`bincount` 與 `digitize` 進行頻率統計與數值區間分箱（Binning）。
- 使用 `np.cov` 與 `np.corrcoef` 計算多變數間的共變異數矩陣與皮爾森相關係數矩陣。

重點觀念：
- `np.bincount` 專為非負整數計數設計，速度極快，並支援 `weights` 參數做加權累加。
- `np.corrcoef(x, y)` 回傳的相關係數介於 -1 與 +1 之間，對角線恆為 1.0。
"""

import numpy as np


def main() -> None:
    # 1. histogram：將連續成績分布統計至指定區間
    scores = np.array([55, 62, 68, 71, 75, 79, 82, 85, 88, 92, 97])
    bins = [0, 60, 70, 80, 90, 100]
    counts, edges = np.histogram(scores, bins=bins)
    print("成績:", scores)
    print("區間邊界:", edges)
    print("各區間人數 (histogram):", counts)

    # 2. digitize：標記每筆分數落在哪個等級區間
    cutoffs = np.array([60, 70, 80, 90])
    labels = np.array(["F", "D", "C", "B", "A"])
    grade_idx = np.digitize(scores, bins=cutoffs)
    print("對應等第 (digitize):", labels[grade_idx])

    # 3. bincount：快速統計非負整數出現次數與加權總和
    print("\n--- bincount 快速計數 ---")
    item_ids = np.array([0, 2, 1, 2, 2, 0])
    prices = np.array([10.0, 25.0, 15.0, 25.0, 25.0, 10.0])
    print("各商品售出數量:", np.bincount(item_ids))
    print("各商品銷售總額:", np.bincount(item_ids, weights=prices))

    # 4. 共變異數與相關係數
    print("\n--- 共變異數與相關係數 ---")
    study_hours = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    exam_scores = np.array([52.0, 61.0, 70.0, 82.0, 91.0])
    cov_mat = np.cov(study_hours, exam_scores)
    corr_mat = np.corrcoef(study_hours, exam_scores)
    print("共變異數矩陣:\n", np.round(cov_mat, 3))
    print("皮爾森相關係數矩陣:\n", np.round(corr_mat, 4))


if __name__ == "__main__":
    main()
