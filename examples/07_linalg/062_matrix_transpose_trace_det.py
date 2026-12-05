"""範例 062：矩陣跡、行列式與秩 (trace, det, matrix_rank, matrix_power)

學習目標：
- 計算方陣的跡 (trace)、行列式 (determinant) 與矩陣的秩 (rank)。
- 使用 `np.linalg.matrix_power` 計算方陣的整數次方（含負次方與零次方）。
- 透過行列式與秩判斷矩陣是否為奇異矩陣（不可逆）。

重點觀念：
- 跡為主對角線元素之和，等於所有特徵值之和。
- 行列式為 0（或接近 0）代表矩陣奇異、不可逆，且秩小於方陣維度。
- `matrix_power(A, n)` 使用快速冪演算法，比重複寫 `A @ A @ ...` 更高效且精簡。
"""

import numpy as np


def main() -> None:
    # 1. 可逆方陣的基本性質
    A = np.array([[4.0, 2.0, 1.0], [0.0, 3.0, -1.0], [2.0, 1.0, 5.0]])
    print("=== 可逆方陣 A ===")
    print(A)
    print("轉置 A.T =\n", A.T)
    print("跡 np.trace(A)        =", np.trace(A))
    print("行列式 np.linalg.det  =", f"{np.linalg.det(A):.4f}")
    print("秩 matrix_rank(A)     =", np.linalg.matrix_rank(A))

    # 2. 奇異矩陣（線性相依列）
    S = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])
    print("\n=== 奇異矩陣 S（第 2 列為第 1 列的 2 倍）===")
    print("行列式 np.linalg.det(S) =", f"{np.linalg.det(S):.4e}")
    print("秩 matrix_rank(S)       =", np.linalg.matrix_rank(S))

    # 3. 矩陣次方：以馬可夫轉移矩陣為例
    P = np.array([[0.8, 0.2], [0.3, 0.7]])
    print("\n=== 矩陣次方 np.linalg.matrix_power ===")
    print("P^0（單位矩陣）=\n", np.linalg.matrix_power(P, 0))
    print("P^1 =\n", np.linalg.matrix_power(P, 1))
    print("P^5 =\n", np.round(np.linalg.matrix_power(P, 5), 4))
    print("P^50（趨近穩態分布）=\n", np.round(np.linalg.matrix_power(P, 50), 4))

    # 4. 負次方即為反矩陣的次方
    A_inv_sq = np.linalg.matrix_power(A, -2)
    print("\nA^(-2) @ A^2 是否近似單位矩陣：", np.allclose(A_inv_sq @ (A @ A), np.eye(3)))


if __name__ == "__main__":
    main()
