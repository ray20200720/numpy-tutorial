"""範例 041：基本聚合運算 (`sum`, `prod`, `min`, `max`) 與 `axis`, `keepdims` 參數

學習目標：
- 掌握陣列聚合運算 `sum`、`prod`、`min`、`max` 的基本用法。
- 徹底理解 `axis`（沿哪個軸壓縮）與 `keepdims=True`（維持維度以利廣播）的作用。

重點觀念：
- `axis=None`（預設）會將整個陣列展平後聚合成單一純量。
- 對二維陣列 `(rows, cols)` 而言，`axis=0` 沿列方向壓縮（得到每欄統計），`axis=1` 沿欄方向壓縮（得到每列統計）。
- `keepdims=True` 會保留被壓縮的軸為長度 1，讓結果可直接與原陣列廣播運算。
"""

import numpy as np


def main() -> None:
    # 3 位學生 × 4 科成績
    scores = np.array(
        [
            [80, 90, 75, 85],
            [70, 88, 92, 78],
            [95, 85, 89, 91],
        ]
    )
    print("成績矩陣 (3x4):\n", scores)

    # 全域聚合
    print("\n--- 全域聚合 ---")
    print("總分 sum:", np.sum(scores))
    print("最低分 min:", np.min(scores), "最高分 max:", np.max(scores))
    print("第一列連乘 prod:", np.prod(scores[0]))

    # 指定 axis
    print("\n--- 指定 axis ---")
    print("每科總分 (axis=0):", np.sum(scores, axis=0))
    print("每人總分 (axis=1):", np.sum(scores, axis=1))
    print("每科最高 (axis=0):", np.max(scores, axis=0))
    print("每人最低 (axis=1):", np.min(scores, axis=1))

    # keepdims=True：計算每科成績佔該位學生總分的比例
    print("\n--- keepdims=True 與廣播搭配 ---")
    row_sum = np.sum(scores, axis=1, keepdims=True)  # shape (3, 1)
    print("每人總分 shape (keepdims=True):", row_sum.shape)
    ratios = scores / row_sum
    print("各科佔個人總分比例:\n", np.round(ratios, 3))


if __name__ == "__main__":
    main()
