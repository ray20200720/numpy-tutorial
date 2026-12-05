"""範例 089：批次矩陣運算 (3D/4D 張量使用 `@` 與 `np.einsum` 批次轉換)

學習目標：
- 學會使用 `@` (`np.matmul`) 對 3D/4D 張量進行批次矩陣乘法，避免用 Python 迴圈逐筆相乘。
- 學會使用 `np.einsum` 精確表達多軸張量縮併（例如批次點積、雙線性形式、多頭注意力得分）。
- 比較批次向量化運算與逐筆迴圈的效能差異。

重點觀念：
- `@` 運算子將最後兩個維度視為矩陣 `(..., M, K) @ (..., K, N) -> (..., M, N)`，前面的維度自動支援廣播。
- `np.einsum` 使用愛因斯坦求和記號，能在一行內清楚描述任意維度的轉置、批次內積與張量收縮，並可加上 `optimize=True` 自動最佳化收縮順序。
- 深度學習與幾何變換中，批次矩陣運算能充分發揮底層 BLAS 函式庫的平行效能。
"""

import time
import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)

    print("=== 1. 3D 批次矩陣乘法：一次對多組點雲套用不同旋轉/線性矩陣 ===")
    batch_size, n_points, dim = 64, 50, 3
    transforms = rng.standard_normal((batch_size, dim, dim))  # (B, 3, 3)
    points = rng.standard_normal((batch_size, n_points, dim))  # (B, N, 3)

    # 方法 A：Python 迴圈逐批計算
    t0 = time.perf_counter()
    res_loop = np.empty_like(points)
    for b in range(batch_size):
        res_loop[b] = points[b] @ transforms[b].T
    t_loop = time.perf_counter() - t0

    # 方法 B：直接使用 @ 批次運算 (利用 swapaxes 將最後兩軸轉置)
    t0 = time.perf_counter()
    res_matmul = points @ transforms.swapaxes(-1, -2)
    t_matmul = time.perf_counter() - t0

    # 方法 C：使用 np.einsum 明確指定軸索引
    t0 = time.perf_counter()
    res_einsum = np.einsum("bni,bji->bnj", points, transforms)
    t_einsum = time.perf_counter() - t0

    assert np.allclose(res_loop, res_matmul)
    assert np.allclose(res_loop, res_einsum)
    print(f"輸出形狀: {res_matmul.shape}")
    print(f"  迴圈耗時  : {t_loop * 1000:.3f} ms")
    print(f"  @ 批次耗時: {t_matmul * 1000:.3f} ms")
    print(f"  einsum耗時: {t_einsum * 1000:.3f} ms")

    print("\n=== 2. 4D 張量批次運算：模擬 Transformer 多頭注意力分數 (Q @ K^T) ===")
    # 形狀: (Batch, Heads, SeqLen, HeadDim)
    B, H, T, D = 8, 4, 16, 32
    q = rng.standard_normal((B, H, T, D))
    k = rng.standard_normal((B, H, T, D))

    scores_matmul = (q @ k.swapaxes(-1, -2)) / np.sqrt(D)
    scores_einsum = np.einsum("bhtd,bhsd->bhts", q, k) / np.sqrt(D)

    assert np.allclose(scores_matmul, scores_einsum)
    print(f"Q, K 形狀: {q.shape} -> 注意力分數形狀: {scores_matmul.shape}")

    print("\n=== 3. 常見批次 einsum 實用模式 ===")
    # 批次計算二次型 x^T A x（例如馬氏距離平方）
    A = rng.standard_normal((10, 4, 4))
    x = rng.standard_normal((10, 4))
    quad_forms = np.einsum("bi,bij,bj->b", x, A, x)
    print(f"批次二次型 x^T A x 結果形狀: {quad_forms.shape}, 前 3 筆: {np.round(quad_forms[:3], 3)}")


if __name__ == "__main__":
    main()
