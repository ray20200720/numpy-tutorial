"""範例 094：用 NumPy (SVD / 共變異數特徵分解) 從零實作主成分分析 (PCA) 降維與解釋變異量比例

學習目標：
- 理解主成分分析（PCA）的數學步驟：資料中心化、奇異值分解（SVD）與投影降維。
- 學會從奇異值 `S` 計算各主成分的解釋變異量（Explained Variance）與累積解釋比例。
- 驗證 SVD 法與共變異數矩陣特徵分解（`np.linalg.eigh`）得到的結果一致，並計算降維重建誤差。

重點觀念：
- 實務上優先使用中心化矩陣的 SVD（`np.linalg.svd(X_centered, full_matrices=False)`），數值穩定性優於直接組裝 `X.T @ X`。
- 奇異值 `S` 與樣本共變異數特徵值 `lambda` 的關係為 `lambda = S^2 / (n - 1)`。
- 透過將降維後的座標 `Z = X_centered @ W` 乘回 `W.T` 並加回平均值，即可近似重建原始高維資料。
"""

import numpy as np


def main() -> None:
    print("=== 純 NumPy 從零實作主成分分析 (PCA) ===")
    rng = np.random.default_rng(42)

    # 1. 生成具有高度相關性的 4 維資料（實際內在維度主要為 2 維）
    n_samples = 300
    latent = rng.standard_normal((n_samples, 2))
    mixing = np.array(
        [
            [2.0, 1.5, -1.0, 0.5],
            [-0.5, 1.2, 1.8, -1.4],
        ]
    )
    X = latent @ mixing + rng.normal(0.0, 0.15, size=(n_samples, 4))

    # 2. 資料中心化（減去各特徵平均值）
    mean = X.mean(axis=0)
    X_centered = X - mean

    # 3. 方法 A：使用 SVD 計算 PCA
    _, singular_vals, vt = np.linalg.svd(X_centered, full_matrices=False)
    explained_var = (singular_vals**2) / (n_samples - 1)
    explained_ratio = explained_var / explained_var.sum()
    cum_ratio = np.cumsum(explained_ratio)

    print(f"原始資料形狀: {X.shape}")
    print("\n各主成分解釋變異量比例:")
    for i, (var, ratio, cum) in enumerate(zip(explained_var, explained_ratio, cum_ratio), start=1):
        print(f"  PC{i}: 變異量={var:6.3f} | 比例={ratio * 100:5.2f}% | 累積={cum * 100:6.2f}%")

    # 4. 方法 B：使用共變異數矩陣特徵分解 (eigh) 驗證
    cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)
    eigvals, _ = np.linalg.eigh(cov_matrix)
    eigvals_desc = eigvals[::-1]  # eigh 回傳由小到大，反轉為由大到小
    assert np.allclose(explained_var, eigvals_desc)
    print("\n驗證：SVD 與共變異數矩陣特徵分解 (eigh) 所得特徵值完全一致！")

    # 5. 降維至 k = 2 維並重建資料
    k = 2
    components = vt[:k].T  # 形狀 (4, 2)
    Z = X_centered @ components  # 降維後形狀 (300, 2)
    X_reconstructed = Z @ components.T + mean

    mse = np.mean((X - X_reconstructed) ** 2)
    print(f"\n降至 {k} 維後形狀: {Z.shape}")
    print(f"保留變異量: {cum_ratio[k - 1] * 100:.2f}% | 重建均方誤差 (MSE): {mse:.5f}")


if __name__ == "__main__":
    main()
