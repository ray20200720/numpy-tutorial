"""範例 069：QR 分解與 Cholesky 分解 (linalg.qr, linalg.cholesky)

學習目標：
- 使用 `np.linalg.qr` 將矩陣分解為正交矩陣 `Q` 與上三角矩陣 `R`。
- 使用 `np.linalg.cholesky` 將對稱正定矩陣分解為下三角矩陣 `L @ L.T`。
- 實作利用 Cholesky 分解產生指定共變異數矩陣的多元常態樣本。

重點觀念：
- QR 分解常用於數值穩定的最小平方問題與特徵值演算法，滿足 `Q.T @ Q = I`。
- Cholesky 分解僅適用於對稱正定矩陣（特徵值皆大於 0），計算速度約為 LU 分解的兩倍。
- 若 `Z ~ N(0, I)`，則 `X = μ + Z @ L.T` 的共變異數矩陣即為 `Σ = L @ L.T`。
"""

import numpy as np


def main() -> None:
    # 1. QR 分解：A = Q @ R
    A = np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 1.0], [5.0, 6.0, 2.0], [7.0, 8.0, 4.0]])
    Q, R = np.linalg.qr(A)

    print("=== QR 分解 ===")
    print(f"A: {A.shape}, Q: {Q.shape}, R: {R.shape}")
    print("R（上三角矩陣）=\n", np.round(R, 3))
    print("驗證 Q.T @ Q == I：", np.allclose(Q.T @ Q, np.eye(3)))
    print("驗證 Q @ R == A  ：", np.allclose(Q @ R, A))

    # 2. Cholesky 分解：Sigma = L @ L.T（對稱正定矩陣）
    Sigma = np.array([[4.0, 2.0, 0.6], [2.0, 5.0, 1.0], [0.6, 1.0, 3.0]])
    L = np.linalg.cholesky(Sigma)

    print("\n=== Cholesky 分解 ===")
    print("L（下三角矩陣）=\n", np.round(L, 4))
    print("驗證 L @ L.T == Sigma：", np.allclose(L @ L.T, Sigma))

    # 3. 實務應用：利用 L 產生具相關性的多維常態亂數
    rng = np.random.default_rng(123)
    z = rng.standard_normal((50_000, 3))
    samples = z @ L.T
    emp_cov = np.cov(samples, rowvar=False)

    print("\n=== 應用：產生具目標共變異數的樣本 ===")
    print("目標共變異數 Sigma =\n", Sigma)
    print("樣本共變異數（50,000 筆）=\n", np.round(emp_cov, 2))


if __name__ == "__main__":
    main()
