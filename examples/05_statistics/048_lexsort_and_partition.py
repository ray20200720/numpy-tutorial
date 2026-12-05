"""範例 048：多鍵排序 (`lexsort`) 與部分排序 (`partition`, `argpartition` 找 Top-K)

學習目標：
- 使用 `np.lexsort` 進行多欄位（多鍵）字典序排序。
- 使用 `np.partition` 與 `np.argpartition` 以 O(N) 線性時間快速找出 Top-K 元素。

重點觀念：
- `np.lexsort((secondary_key, primary_key))` 的鍵順序是「最後一個鍵為主要排序鍵」！
- 若只需要前 K 大或前 K 小元素而不需完整排序，`argpartition`（O(N)）遠快於 `argsort`（O(N log N)）。
"""

import numpy as np


def main() -> None:
    # 1. lexsort 多鍵排序：先依「部門」升冪，再依「分數」降冪
    depts = np.array(["B", "A", "B", "A", "B", "A"])
    scores = np.array([85, 90, 92, 75, 85, 90])
    names = np.array(["小周", "小陳", "小林", "小王", "小張", "小李"])

    # 注意：最後傳入的鍵是主要排序鍵（depts 主鍵，-scores 次鍵）
    order = np.lexsort((-scores, depts))
    print("--- lexsort 多鍵排序（部門升冪 -> 分數降冪）---")
    for idx in order:
        print(f"部門 {depts[idx]} | 分數 {scores[idx]} | {names[idx]}")

    # 2. partition / argpartition 快速找 Top-K
    print("\n--- argpartition 找前 3 大值 (Top-3) ---")
    rng = np.random.default_rng(42)
    values = rng.integers(1, 1000, size=15)
    print("原始數值:", values)

    k = 3
    # 將最大的 k 個元素集中到陣列尾端（不保證這 k 個內部有序）
    top_k_idx = np.argpartition(values, -k)[-k:]
    # 僅針對這 k 個元素再做小規模降冪排序
    top_k_idx_sorted = top_k_idx[np.argsort(values[top_k_idx])[::-1]]

    print(f"Top-{k} 索引:", top_k_idx_sorted)
    print(f"Top-{k} 數值:", values[top_k_idx_sorted])


if __name__ == "__main__":
    main()
