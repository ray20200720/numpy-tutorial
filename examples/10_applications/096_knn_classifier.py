"""範例 096：用純 NumPy 廣播距離矩陣實作 K-最近鄰 (KNN) 分類器並計算準確率

學習目標：
- 學會用 NumPy 廣播一次計算所有測試樣本與訓練樣本間的成對距離矩陣。
- 學會使用 `np.argpartition` 以 O(N) 時間高效找出距離最近的 K 個鄰居，無需完整排序。
- 運用多數決投票預測類別並建立混淆矩陣（Confusion Matrix）與準確率評估。

重點觀念：
- 給定測試集 `(M, D)` 與訓練集 `(N, D)`，透過 `X_test[:, None, :] - X_train[None, :, :]` 可一次產生 `(M, N)` 的距離矩陣。
- 只需要前 K 小元素時，`np.argpartition(dists, kth=k - 1, axis=1)[:, :k]` 比 `np.argsort` 更快。
- KNN 屬於無參數（Non-parametric）惰性學習演算法，特徵尺度差異大時應先做標準化。
"""

import numpy as np


def knn_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int = 5,
    n_classes: int = 3,
) -> np.ndarray:
    """純 NumPy 向量化 K-最近鄰分類器。"""
    # 計算測試集對訓練集的歐氏距離平方矩陣 (M, N)
    diff = X_test[:, None, :] - X_train[None, :, :]
    dists_sq = np.sum(diff * diff, axis=2)

    # 使用 argpartition 快速取得每個測試樣本最近的 k 個訓練樣本索引
    nn_idx = np.argpartition(dists_sq, kth=k - 1, axis=1)[:, :k]
    nn_labels = y_train[nn_idx]  # 形狀 (M, k)

    # 向量化多數決投票：利用 one-hot 比較統計每個類別出現次數
    class_ids = np.arange(n_classes)[None, None, :]  # (1, 1, C)
    votes = (nn_labels[:, :, None] == class_ids).sum(axis=1)  # (M, C)
    return np.argmax(votes, axis=1)


def main() -> None:
    print("=== 純 NumPy 實作 K-最近鄰 (KNN) 分類器 ===")
    rng = np.random.default_rng(42)

    # 1. 生成 3 類別 2D 合成資料集（每類 100 筆，共 300 筆）
    centers = np.array([[0.0, 0.0], [2.5, 0.5], [1.2, 2.6]])
    X_list, y_list = [], []
    for cls_id, center in enumerate(centers):
        X_list.append(rng.normal(loc=center, scale=0.85, size=(100, 2)))
        y_list.append(np.full(100, cls_id, dtype=np.int64))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    # 2. 隨機打散並切分訓練集 (80%) 與測試集 (20%)
    perm = rng.permutation(len(X))
    split = int(0.8 * len(X))
    X_train, y_train = X[perm[:split]], y[perm[:split]]
    X_test, y_test = X[perm[split:]], y[perm[split:]]

    print(f"訓練集: {X_train.shape[0]} 筆 | 測試集: {X_test.shape[0]} 筆 | 類別數: 3")

    # 3. 測試不同 K 值的分類準確率
    for k in (1, 3, 5, 9):
        preds = knn_predict(X_train, y_train, X_test, k=k, n_classes=3)
        acc = np.mean(preds == y_test)
        print(f"  K = {k:2d} -> 測試集準確率: {acc * 100:5.2f}%")

    # 4. 顯示 K=5 的混淆矩陣
    best_preds = knn_predict(X_train, y_train, X_test, k=5, n_classes=3)
    cm = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cm, (y_test, best_preds), 1)
    print("\nK = 5 混淆矩陣（列=真實類別，欄=預測類別）:")
    print(cm)


if __name__ == "__main__":
    main()
