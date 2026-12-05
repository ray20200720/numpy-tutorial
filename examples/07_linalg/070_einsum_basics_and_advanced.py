"""範例 070：愛因斯坦求和約定 (np.einsum) 完整指南

學習目標：
- 掌握 `np.einsum` 的下標語法：自由指標、重複求和指標與輸出指標。
- 用 `einsum` 統一表達轉置、跡、內積、外積、矩陣乘法與批次矩陣乘法。
- 了解 `optimize=True` 在多張量縮併時的效能優化效果。

重點觀念：
- 出現於輸入但未出現於輸出 `->` 右側的指標，會自動沿該軸加總。
- 同一張量內重複的指標（如 `ii`）代表取對角線，若未輸出（`ii->`）即為跡。
- 處理 3 個以上張量相乘時加上 `optimize=True`，可自動尋找最佳縮併順序。
"""

import numpy as np


def main() -> None:
    u = np.array([1.0, 2.0, 3.0])
    v = np.array([4.0, 5.0, 6.0])
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 1.0]])
    S = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])

    print("=== 單張量操作 ===")
    print("轉置 'ij->ji' 相同：", np.array_equal(np.einsum("ij->ji", A), A.T))
    print("對角線 'ii->i'    ：", np.einsum("ii->i", S))
    print("跡 'ii->'         ：", np.einsum("ii->", S))
    print("各欄總和 'ij->j'  ：", np.einsum("ij->j", A))

    print("\n=== 雙張量操作 ===")
    print("向量內積 'i,i->'      ：", np.einsum("i,i->", u, v))
    print("向量外積 'i,j->ij' =\n", np.einsum("i,j->ij", u, v))
    print("矩陣乘法 'ik,kj->ij' =\n", np.einsum("ik,kj->ij", A, B))
    print("逐元素乘積加總 'ij,ij->'：", np.einsum("ij,ij->", A, A))

    # 批次矩陣乘法 (Batch Matmul)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5, 3, 4))
    Y = rng.standard_normal((5, 4, 2))
    batch_prod = np.einsum("bij,bjk->bik", X, Y)
    print("\n=== 進階：批次矩陣乘法與多張量縮併 ===")
    print("批次乘 'bij,bjk->bik' 形狀：", batch_prod.shape)
    print("與 X @ Y 相同：", np.allclose(batch_prod, X @ Y))

    # 雙線性形式 x^T S y（一次計算多筆樣本）
    P = rng.standard_normal((10, 3))
    Q = rng.standard_normal((10, 3))
    bilinear = np.einsum("ni,ij,nj->n", P, S, Q, optimize=True)
    print("批次雙線性形式 'ni,ij,nj->n' 形狀：", bilinear.shape)


if __name__ == "__main__":
    main()
