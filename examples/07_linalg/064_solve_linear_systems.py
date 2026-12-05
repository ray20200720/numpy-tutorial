"""範例 064：解線性聯立方程組 (linalg.solve vs inv 比較)

學習目標：
- 使用 `np.linalg.solve(A, b)` 解 `Ax = b` 與多組右側向量 `AX = B`。
- 比較 `linalg.solve` 與先求反矩陣 `inv(A) @ b` 在精度與執行效率上的差異。
- 認識病態矩陣（Hilbert 矩陣）下的數值穩定性差異。

重點觀念：
- 解線性方程組永遠優先使用 `np.linalg.solve`，而非 `np.linalg.inv(A) @ b`。
- `solve` 內部採用 LU 分解直接消去，計算量更少、數值誤差更低。
- `solve` 同時支援右側為 2D 矩陣，一次解多組聯立方程組。
"""

import time
import numpy as np


def main() -> None:
    # 1. 基本線性方程組：
    #    2x +  y -  z =  8
    #   -3x -  y + 2z = -11
    #   -2x +  y + 2z = -3
    A = np.array([[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]])
    b = np.array([8.0, -11.0, -3.0])

    x = np.linalg.solve(A, b)
    print("=== 基本線性聯立方程組 ===")
    print("解 x =", x)
    print("驗證 A @ x == b：", np.allclose(A @ x, b))

    # 2. 一次解多組右側向量 AX = B
    B = np.column_stack([b, np.array([1.0, 0.0, 2.0])])
    X = np.linalg.solve(A, B)
    print("\n=== 同時解兩組右側向量 ===")
    print("X =\n", np.round(X, 4))
    print("驗證 A @ X == B：", np.allclose(A @ X, B))

    # 3. 精度比較：以病態的 Hilbert 矩陣測試
    n = 10
    i, j = np.ogrid[1 : n + 1, 1 : n + 1]
    H = 1.0 / (i + j - 1.0)
    x_true = np.ones(n)
    b_h = H @ x_true

    x_solve = np.linalg.solve(H, b_h)
    x_inv = np.linalg.inv(H) @ b_h
    print("\n=== 精度比較 (10x10 Hilbert 矩陣) ===")
    print(f"條件數 cond(H)   = {np.linalg.cond(H):.2e}")
    print(f"solve 最大誤差   = {np.max(np.abs(x_solve - x_true)):.2e}")
    print(f"inv @ b 最大誤差 = {np.max(np.abs(x_inv - x_true)):.2e}")

    # 4. 效率比較：300x300 隨機系統
    rng = np.random.default_rng(0)
    M = rng.standard_normal((300, 300))
    rhs = rng.standard_normal(300)

    t0 = time.perf_counter()
    _ = np.linalg.solve(M, rhs)
    t_solve = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = np.linalg.inv(M) @ rhs
    t_inv = (time.perf_counter() - t0) * 1000

    print("\n=== 執行時間比較 (300x300) ===")
    print(f"linalg.solve : {t_solve:.2f} ms")
    print(f"linalg.inv   : {t_inv:.2f} ms")


if __name__ == "__main__":
    main()
