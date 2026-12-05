"""範例 063：反矩陣與偽反矩陣 (linalg.inv, linalg.pinv)

學習目標：
- 使用 `np.linalg.inv` 求可逆方陣的反矩陣，並驗證 `A @ A^-1 = I`。
- 使用 `np.linalg.pinv` 求長方陣或奇異方陣的 Moore-Penrose 偽反矩陣。
- 理解浮點數誤差下應使用 `np.allclose` 驗證矩陣恆等式。

重點觀念：
- 只有滿秩方陣才有反矩陣；對奇異矩陣呼叫 `inv` 會拋出 `LinAlgError`。
- 偽反矩陣 `A^+` 透過 SVD 計算，對任意形狀矩陣皆存在，且滿足 `A @ A^+ @ A = A`。
- 當矩陣條件數（condition number）很大時，求反矩陣會放大數值誤差。
"""

import numpy as np


def main() -> None:
    # 1. 可逆方陣的反矩陣
    A = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    A_inv = np.linalg.inv(A)

    print("=== 可逆方陣與反矩陣 ===")
    print("A =\n", A)
    print("A^-1 =\n", np.round(A_inv, 4))
    product = A @ A_inv
    print("A @ A^-1 =\n", np.round(product, 6))
    print("驗證 A @ A^-1 == I：", np.allclose(product, np.eye(3)))

    # 2. 奇異矩陣呼叫 inv 會失敗
    S = np.array([[1.0, 2.0], [2.0, 4.0]])
    print("\n=== 奇異矩陣處理 ===")
    try:
        np.linalg.inv(S)
    except np.linalg.LinAlgError as err:
        print("np.linalg.inv(S) 拋出例外：", err)

    # 改用偽反矩陣 pinv
    S_pinv = np.linalg.pinv(S)
    print("S 的偽反矩陣 S^+ =\n", np.round(S_pinv, 4))
    print("驗證 S @ S^+ @ S == S：", np.allclose(S @ S_pinv @ S, S))

    # 3. 非方陣（3x2 高瘦矩陣）的左偽反矩陣
    M = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    M_pinv = np.linalg.pinv(M)
    print("\n=== 長方陣 (3x2) 偽反矩陣 ===")
    print("M^+ 形狀：", M_pinv.shape)
    print("M^+ @ M（近似 2x2 單位矩陣）=\n", np.round(M_pinv @ M, 6))
    print("驗證 M^+ @ M == I_2：", np.allclose(M_pinv @ M, np.eye(2)))


if __name__ == "__main__":
    main()
