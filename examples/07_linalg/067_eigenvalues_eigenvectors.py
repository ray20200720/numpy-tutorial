"""範例 067：特徵值與特徵向量 (linalg.eig, linalg.eigh)

學習目標：
- 使用 `np.linalg.eig` 求一般方陣的特徵值與特徵向量，並驗證 `A @ v = λ * v`。
- 使用 `np.linalg.eigh` 求解實對稱（或 Hermitian）矩陣的特徵分解。
- 理解特徵向量矩陣中「每一行 (column)」代表一個特徵向量。

重點觀念：
- `eig` 回傳的 `vecs[:, i]` 是對應第 `i` 個特徵值 `vals[i]` 的單位特徵向量。
- 一般非對稱矩陣可能出現複數特徵值（例如旋轉矩陣）。
- 對稱矩陣保證特徵值皆為實數且特徵向量兩兩正交；務必改用 `eigh`，更快且特徵值已由小到大排序。
"""

import numpy as np


def main() -> None:
    # 1. 一般方陣的特徵分解
    A = np.array([[4.0, 1.0], [2.0, 3.0]])
    vals, vecs = np.linalg.eig(A)

    print("=== 一般方陣 np.linalg.eig ===")
    print("特徵值：", vals)
    for i in range(len(vals)):
        v = vecs[:, i]
        ok = np.allclose(A @ v, vals[i] * v)
        print(f"特徵值 {vals[i]:.2f}, 特徵向量 {np.round(v, 4)}, 驗證 A@v==λv: {ok}")

    # 2. 旋轉矩陣會產生複數特徵值
    theta = np.pi / 2
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    r_vals, _ = np.linalg.eig(R)
    print("\n=== 90 度旋轉矩陣的複數特徵值 ===")
    print(np.round(r_vals, 4))

    # 3. 實對稱矩陣使用 eigh（保證實數特徵值與正交特徵向量）
    S = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    s_vals, Q = np.linalg.eigh(S)

    print("\n=== 實對稱矩陣 np.linalg.eigh ===")
    print("特徵值（升冪排列）：", np.round(s_vals, 4))
    print("正交性驗證 Q.T @ Q == I：", np.allclose(Q.T @ Q, np.eye(3)))

    # 譜分解重建：S = Q @ diag(λ) @ Q.T
    S_recon = Q @ np.diag(s_vals) @ Q.T
    print("重建驗證 Q @ diag(λ) @ Q.T == S：", np.allclose(S_recon, S))


if __name__ == "__main__":
    main()
