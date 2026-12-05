"""範例 038：無緩衝原地操作 `np.add.at`（解決重複索引累加問題）

學習目標：
- 理解為什麼 `arr[idx] += val` 在 `idx` 含重複索引時會產生非預期結果。
- 使用 `np.add.at`（以及 `np.maximum.at` 等）正確完成重複索引的原地更新。

重點觀念：
- Python 的 `arr[idx] += 1` 會先一次性讀取緩衝區再寫回，重複出現的索引只會被更新一次。
- `ufunc.at(a, indices, b)` 執行「無緩衝（unbuffered）」原地運算，每次索引出現都會依序套用。
"""

import numpy as np


def main() -> None:
    # 模擬投票或直方圖計數：索引 1 出現 3 次，索引 3 出現 2 次
    indices = np.array([1, 3, 1, 1, 3, 0])

    # 錯誤示範：一般花式索引 += 會有緩衝覆蓋問題
    wrong_counts = np.zeros(5, dtype=np.int64)
    wrong_counts[indices] += 1
    print("索引序列:", indices)
    print("錯誤做法 (counts[indices] += 1):", wrong_counts)

    # 正確做法：使用 np.add.at 進行無緩衝累加
    right_counts = np.zeros(5, dtype=np.int64)
    np.add.at(right_counts, indices, 1)
    print("正確做法 (np.add.at)           :", right_counts)

    # 進階應用：依類別 ID 累加不同權重（金額）
    print("\n--- 依分類 ID 累加金額 ---")
    categories = np.array([0, 2, 0, 1, 2, 0])
    amounts = np.array([100, 50, 200, 75, 120, 50])
    totals = np.zeros(3, dtype=np.int64)
    np.add.at(totals, categories, amounts)
    print("分類總金額:", totals)

    # 其他 ufunc.at：計算各分類的最大值
    max_per_cat = np.zeros(3, dtype=np.int64)
    np.maximum.at(max_per_cat, categories, amounts)
    print("分類最大單筆金額:", max_per_cat)


if __name__ == "__main__":
    main()
