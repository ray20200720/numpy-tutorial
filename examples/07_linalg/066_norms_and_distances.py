"""範例 066：向量與矩陣範數 (linalg.norm：L1, L2, L∞, Frobenius, 餘弦相似度)

學習目標：
- 計算向量的 L1、L2、L∞ 範數與常見距離（曼哈頓距離、歐氏距離）。
- 計算矩陣的 Frobenius 範數與譜範數 (2-norm)。
- 利用範數對向量進行單位化，並計算批次餘弦相似度。

重點觀念：
- `np.linalg.norm(v, ord=...)` 預設計算向量 L2 範數與矩陣 Frobenius 範數。
- 透過 `axis` 與 `keepdims=True` 可對二維資料的每一列同時做 L2 正規化。
- 兩向量單位化後的內積即為餘弦相似度，範圍介於 `[-1, 1]`。
"""

import numpy as np


def main() -> None:
    # 1. 向量範數：L1, L2, L∞
    v = np.array([3.0, -4.0, 12.0])
    print("=== 向量範數 ===")
    print("v =", v)
    print("L1 範數 (曼哈頓):", np.linalg.norm(v, ord=1))
    print("L2 範數 (歐氏)  :", np.linalg.norm(v, ord=2))
    print("L∞ 範數 (最大絕對值):", np.linalg.norm(v, ord=np.inf))

    # 2. 兩點距離
    p1 = np.array([1.0, 2.0, 3.0])
    p2 = np.array([4.0, 6.0, 3.0])
    print("\n=== 兩點距離 ===")
    print("歐氏距離  :", np.linalg.norm(p1 - p2))
    print("曼哈頓距離:", np.linalg.norm(p1 - p2, ord=1))

    # 3. 矩陣範數
    M = np.array([[1.0, 2.0], [3.0, 4.0]])
    print("\n=== 矩陣範數 ===")
    print("Frobenius 範數:", f"{np.linalg.norm(M, ord='fro'):.4f}")
    print("譜範數 (ord=2):", f"{np.linalg.norm(M, ord=2):.4f}")
    print("核範數 (ord='nuc'):", f"{np.linalg.norm(M, ord='nuc'):.4f}")

    # 4. 批次 L2 正規化與餘弦相似度矩陣
    embeddings = np.array([
        [1.0, 2.0, 0.0],
        [2.0, 4.0, 0.0],   # 與第 0 列同方向
        [-1.0, -2.0, 0.0], # 與第 0 列反方向
        [0.0, 0.0, 5.0],   # 與第 0 列正交
    ])
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit_vecs = embeddings / norms
    cos_sim = unit_vecs @ unit_vecs.T

    print("\n=== 餘弦相似度矩陣 ===")
    print(np.round(cos_sim, 3))


if __name__ == "__main__":
    main()
