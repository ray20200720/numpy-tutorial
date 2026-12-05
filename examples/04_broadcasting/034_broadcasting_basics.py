"""範例 034：廣播機制 (Broadcasting) 基礎規則與相容性範例

學習目標：
- 理解 NumPy 廣播（Broadcasting）的兩大核心規則。
- 學會判斷兩個不同形狀（shape）的陣列是否相容，以及如何用 `np.newaxis` 對齊維度。

重點觀念：
- 規則 1（尾端對齊）：從最右邊的維度開始逐一比對；維度較少的陣列會在左邊補 1。
- 規則 2（相容條件）：每個對應維度必須「相等」或「其中一個為 1」，否則拋出 `ValueError`。
- 廣播不會真的複製資料，而是透過 stride=0 虛擬擴展，兼具速度與記憶體效率。
"""

import numpy as np


def main() -> None:
    # 案例 1：陣列與純量（shape (3,) 與 ()）
    a = np.array([1, 2, 3])
    print("陣列 + 純量:", a + 10)

    # 案例 2：(2, 3) 與 (3,) -> (3,) 視為 (1, 3) 並沿 axis=0 擴展
    m = np.array([[1, 2, 3], [4, 5, 6]])
    row_bias = np.array([10, 20, 30])
    print("\n(2, 3) + (3,):\n", m + row_bias)

    # 案例 3：(2, 3) 與 (2, 1) -> 沿 axis=1 擴展
    col_bias = np.array([[100], [200]])
    print("\n(2, 3) + (2, 1):\n", m + col_bias)

    # 案例 4：利用 np.newaxis (或 None) 調整形狀以觸發廣播
    col_vec = np.array([100, 200])[:, np.newaxis]  # shape (2, 1)
    print("\n利用 np.newaxis 建立 (2, 1) 相加:\n", m + col_vec)

    # 案例 5：檢查形狀相容性（np.broadcast_shapes）
    print("\n--- 形狀相容性檢查 ---")
    pairs = [((4, 1, 3), (5, 3)), ((2, 3), (2,))]
    for s1, s2 in pairs:
        try:
            out_shape = np.broadcast_shapes(s1, s2)
            print(f"{s1} 與 {s2} 相容 -> 廣播後形狀 {out_shape}")
        except ValueError as err:
            print(f"{s1} 與 {s2} 不相容 -> {err}")


if __name__ == "__main__":
    main()
