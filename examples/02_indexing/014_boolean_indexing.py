"""範例 014：布林遮罩（Boolean Indexing）條件篩選。

學習目標：
- 利用比較運算子產生布林陣列（mask），並篩選符合條件的元素。
- 使用布林遮罩進行條件統計與原地數值修改。

重點觀念：
- 布林索引回傳的是一維的 **copy**（獨立副本），而非 view。
- 布林遮罩可直接用於賦值，例如將異常值或負數批次替換為 0。
"""

import numpy as np


def main() -> None:
    scores = np.array([58, 72, 95, 43, 88, 60, 100, 39])
    print("原始成績：", scores)

    # 1. 建立布林遮罩
    passed_mask = scores >= 60
    print("及格遮罩 (scores >= 60)：", passed_mask)

    # 2. 使用遮罩篩選元素（回傳新的一維副本）
    passed_scores = scores[passed_mask]
    print("及格成績：", passed_scores)
    print(f"及格人數：{np.sum(passed_mask)} 人，平均分數：{passed_scores.mean():.1f}\n")

    # 3. 驗證布林索引回傳的是 copy（不共用記憶體）
    print(f"是否共用記憶體：{np.shares_memory(scores, passed_scores)}\n")

    # 4. 二維陣列的布林篩選與原地修改
    temps = np.array([
        [22, -5, 31],
        [-2, 18, 27],
    ])
    print("原始溫度矩陣：\n", temps)
    print("大於 20 度的溫度（會展平為 1D）：", temps[temps > 20])

    # 將負溫度（感測器異常值）就地修正為 0
    cleaned = temps.copy()
    cleaned[cleaned < 0] = 0
    print("將負數歸零後的矩陣：\n", cleaned)


if __name__ == "__main__":
    main()
