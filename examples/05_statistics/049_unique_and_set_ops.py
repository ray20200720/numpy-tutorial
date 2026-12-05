"""範例 049：唯一值計數與集合運算 (`unique`, `isin`, `intersect1d`, `union1d`, `setdiff1d`)

學習目標：
- 使用 `np.unique` 去除重複元素、統計出現次數與還原原陣列（`return_inverse`）。
- 掌握一維集合運算：`isin`、`intersect1d`、`union1d`、`setdiff1d`、`setxor1d`。

重點觀念：
- `np.unique` 回傳的唯一值會自動依升冪排序；設定 `return_counts=True` 可直接完成類別計數。
- 集合運算函式（如 `intersect1d`）皆會自動去重並回傳排序後的一維陣列。
"""

import numpy as np


def main() -> None:
    # 1. unique：去重、計數與反向索引
    tags = np.array(["python", "numpy", "ml", "python", "numpy", "python"])
    uniq_vals, counts = np.unique(tags, return_counts=True)
    print("原始標籤:", tags)
    print("唯一標籤:", uniq_vals)
    print("出現次數:", counts)

    # 搭配 return_inverse 將類別字串編碼成整數 ID（Label Encoding）
    uniq_vals, inverse_idx = np.unique(tags, return_inverse=True)
    print("整數編碼 (return_inverse):", inverse_idx)
    print("還原檢查:", np.array_equal(uniq_vals[inverse_idx], tags))

    # 2. 集合運算（模擬兩批會員 ID）
    print("\n--- 集合運算 ---")
    group_a = np.array([101, 102, 103, 105, 102])
    group_b = np.array([103, 104, 105, 106])
    print("群組 A:", group_a)
    print("群組 B:", group_b)
    print("交集 intersect1d:", np.intersect1d(group_a, group_b))
    print("聯集 union1d    :", np.union1d(group_a, group_b))
    print("差集 setdiff1d (A - B):", np.setdiff1d(group_a, group_b))
    print("對稱差 setxor1d :", np.setxor1d(group_a, group_b))

    # 3. isin：成員資格測試（回傳與原陣列同形狀的布林遮罩）
    mask = np.isin(group_a, group_b)
    print("\ngroup_a 元素是否存在於 group_b (isin):", mask)


if __name__ == "__main__":
    main()
