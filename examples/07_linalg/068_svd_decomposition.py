"""範例 068：奇異值分解 (SVD) 與低秩近似壓縮 (linalg.svd)

學習目標：
- 使用 `np.linalg.svd` 將任意形狀矩陣分解為 `U @ diag(s) @ Vt`。
- 理解精簡 SVD (`full_matrices=False`) 的形狀與記憶體優勢。
- 透過保留前 `k` 個最大奇異值實作矩陣低秩近似（影像壓縮原理）。

重點觀念：
- 奇異值 `s` 為非負實數且已由大到小排序，代表各主軸的能量大小。
- Eckart-Young 定理保證前 `k` 個奇異值重建的矩陣是 Frobenius 範數下的最佳秩 `k` 近似。
- 保留能量比例可由 `cumsum(s^2) / sum(s^2)` 計算。
"""

import numpy as np


def main() -> None:
    # 1. 建立一個具有低秩結構的 40x30 模擬灰階影像矩陣
    rng = np.random.default_rng(7)
    x = np.linspace(0, 2 * np.pi, 30)
    y = np.linspace(0, 2 * np.pi, 40)
    img = (
        np.outer(np.sin(y), np.cos(x))
        + 0.5 * np.outer(np.cos(2 * y), np.sin(2 * x))
        + 0.05 * rng.standard_normal((40, 30))
    )

    # 2. 精簡 SVD 分解
    U, s, Vt = np.linalg.svd(img, full_matrices=False)
    print("=== 精簡 SVD 形狀 ===")
    print(f"img: {img.shape}, U: {U.shape}, s: {s.shape}, Vt: {Vt.shape}")
    print("前 6 個奇異值：", np.round(s[:6], 3))

    # 完整重建驗證
    full_recon = (U * s) @ Vt
    print("完整重建誤差：", f"{np.linalg.norm(img - full_recon):.2e}")

    # 3. 不同秩 k 的低秩近似壓縮比較
    total_energy = float(np.sum(s**2))
    orig_params = img.size
    print("\n=== 低秩近似壓縮比較 ===")
    for k in (1, 2, 3, 5, 10):
        approx = (U[:, :k] * s[:k]) @ Vt[:k, :]
        rel_err = np.linalg.norm(img - approx) / np.linalg.norm(img)
        energy_ratio = float(np.sum(s[:k] ** 2)) / total_energy
        compressed_params = k * (img.shape[0] + img.shape[1] + 1)
        print(
            f"k={k:2d} | 保留能量={energy_ratio:6.2%} | 相對誤差={rel_err:.4f} "
            f"| 參數量={compressed_params}/{orig_params}"
        )


if __name__ == "__main__":
    main()
