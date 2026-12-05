"""範例 061：內積與矩陣乘法 (dot, matmul, @, inner, outer, vecdot)

學習目標：
- 理解向量內積、外積與矩陣乘法的數學定義與 NumPy 對應函式。
- 比較 `@` / `np.matmul`、`np.dot` 與 NumPy 2.0 新增的 `np.vecdot` 差異。
- 掌握高維批次矩陣乘法的形狀規則。

重點觀念：
- 實務上矩陣乘法首選 `@` 運算子（等價於 `np.matmul`），支援批次廣播且不允許純量相乘。
- `np.vecdot` 專門沿指定軸計算向量內積，處理複數時會自動對第一個參數取共軛。
- `np.outer` 計算兩向量外積，結果形狀為 `(len(a), len(b))`。
"""

import numpy as np


def main() -> None:
    # 1. 1D 向量內積與外積
    u = np.array([1.0, 2.0, 3.0])
    v = np.array([4.0, 5.0, 6.0])

    print("=== 1D 向量運算 ===")
    print("u =", u)
    print("v =", v)
    print("np.dot(u, v)    =", np.dot(u, v))
    print("np.inner(u, v)  =", np.inner(u, v))
    print("u @ v           =", u @ v)
    print("np.vecdot(u, v) =", np.vecdot(u, v))
    print("np.outer(u, v) =\n", np.outer(u, v))

    # 2. 2D 矩陣乘法：@ vs np.matmul vs np.dot
    A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)  # (2, 3)
    B = np.array([[7, 8], [9, 10], [11, 12]], dtype=float)  # (3, 2)

    print("\n=== 2D 矩陣乘法 ===")
    C = A @ B
    print("A @ B (形狀", C.shape, "):\n", C)
    print("與 np.matmul(A, B) 相同：", np.array_equal(C, np.matmul(A, B)))
    print("與 np.dot(A, B) 相同：", np.array_equal(C, np.dot(A, B)))

    # 3. 3D 批次矩陣乘法：@ 與 np.dot 的關鍵差異
    rng = np.random.default_rng(42)
    batch_A = rng.integers(0, 5, size=(4, 2, 3))
    batch_B = rng.integers(0, 5, size=(4, 3, 2))
    batch_C = batch_A @ batch_B
    print("\n=== 3D 批次矩陣乘法 ===")
    print("batch_A @ batch_B 形狀：", batch_C.shape)  # (4, 2, 2)
    print("np.dot(batch_A, batch_B) 形狀：", np.dot(batch_A, batch_B).shape)  # (4, 2, 4, 2)

    # 4. np.vecdot 批次向量內積（沿最後一軸）
    vecs_1 = np.array([[1.0, 0.0, 2.0], [3.0, 4.0, 0.0]])
    vecs_2 = np.array([[2.0, 5.0, 1.0], [1.0, 2.0, 9.0]])
    print("\n=== np.vecdot 批次向量內積 ===")
    print("每列內積結果：", np.vecdot(vecs_1, vecs_2))


if __name__ == "__main__":
    main()
