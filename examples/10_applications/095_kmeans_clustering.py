"""範例 095：用純 NumPy 向量化實作 K-Means 分群演算法並評估分群結果

學習目標：
- 理解 K-Means 的交替最佳化流程：指派最近群心（Assignment）與更新群心（Update）。
- 學會用廣播向量化計算所有樣本到各群心的歐氏距離矩陣，免去雙層迴圈。
- 學會計算群內平方誤差總和（Inertia / WCSS）並驗證群心收斂情形。

重點觀念：
- 距離平方矩陣可透過 `((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)` 一次算出形狀 `(N, K)` 的矩陣。
- 每次迭代檢查新舊群心移動量是否小於容忍值 `tol`，即可提早終止收斂。
- 更新群心時若遇到空群集，應保留原群心或重新取樣，避免除以零。
"""

import numpy as np


def kmeans(X: np.ndarray, k: int, max_iters: int = 100, tol: float = 1e-6, seed: int = 42):
    """純 NumPy 向量化 K-Means 分群演算法。"""
    rng = np.random.default_rng(seed)
    # 隨機挑選 k 個不重複樣本作為初始群心
    init_idx = rng.choice(X.shape[0], size=k, replace=False)
    centroids = X[init_idx].copy()

    labels = np.zeros(X.shape[0], dtype=np.int64)
    n_iters = 0
    for it in range(1, max_iters + 1):
        n_iters = it
        # 1. Assignment：計算每個樣本到每個群心的平方距離 (N, K)
        dists_sq = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists_sq, axis=1)

        # 2. Update：重新計算每個群集的質心
        new_centroids = centroids.copy()
        for c in range(k):
            members = X[labels == c]
            if len(members) > 0:
                new_centroids[c] = members.mean(axis=0)

        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break

    inertia = float(np.sum((X - centroids[labels]) ** 2))
    return centroids, labels, inertia, n_iters


def main() -> None:
    print("=== 純 NumPy 實作 K-Means 分群演算法 ===")
    rng = np.random.default_rng(42)

    # 建立 3 個明顯分離的 2D 高斯群集
    true_centers = np.array([[-3.0, -2.0], [3.0, 2.5], [-2.5, 4.0]])
    clusters = [rng.normal(loc=c, scale=0.6, size=(100, 2)) for c in true_centers]
    X = np.vstack(clusters)

    centroids, labels, inertia, n_iters = kmeans(X, k=3, seed=7)

    # 將找到的群心依 x 座標排序，方便與真實群心對照
    order_true = np.argsort(true_centers[:, 0])
    order_pred = np.argsort(centroids[:, 0])

    print(f"資料筆數: {X.shape[0]}, 特徵數: {X.shape[1]}")
    print(f"迭代次數: {n_iters} 次即收斂 | 群內誤差平方和 (Inertia): {inertia:.2f}")

    counts = np.bincount(labels, minlength=3)
    print("\n真實群心 vs 估計群心對照:")
    for idx_t, idx_p in zip(order_true, order_pred):
        print(
            f"  真實={np.round(true_centers[idx_t], 2)} | "
            f"估計={np.round(centroids[idx_p], 2)} | 群內樣本數={counts[idx_p]}"
        )


if __name__ == "__main__":
    main()
