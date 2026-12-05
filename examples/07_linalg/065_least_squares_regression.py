"""範例 065：最小平方法與線性迴歸 (linalg.lstsq)

學習目標：
- 使用 `np.linalg.lstsq` 解超定系統（方程式數量 > 未知數數量）。
- 建構設計矩陣 (Design Matrix) 進行簡單線性迴歸與多元線性迴歸。
- 解讀 `lstsq` 回傳的係數、殘差平方和、秩與奇異值，並計算 R^2。

重點觀念：
- 最小平方法尋找使 `||Ax - b||_2^2` 最小的解 `x`。
- 透過在特徵矩陣中加入全為 1 的常數行，可同時估計斜率與截距。
- `lstsq` 內部使用 SVD，即使特徵之間高度共線也能穩定給出最小範數解。
"""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. 簡單線性迴歸：真實模型 y = 3.5 * x + 1.2 + 雜訊
    n_samples = 50
    x = np.linspace(0.0, 10.0, n_samples)
    y = 3.5 * x + 1.2 + rng.normal(0.0, 0.8, size=n_samples)

    # 設計矩陣 X = [x, 1]
    X = np.column_stack([x, np.ones(n_samples)])
    coef, residuals, rank, singular_vals = np.linalg.lstsq(X, y, rcond=None)
    slope, intercept = coef

    y_pred = X @ coef
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot

    print("=== 簡單線性迴歸 ===")
    print(f"真實參數：斜率 = 3.500, 截距 = 1.200")
    print(f"估計參數：斜率 = {slope:.3f}, 截距 = {intercept:.3f}")
    print(f"殘差平方和 (residuals[0]) = {residuals[0]:.4f} (手動驗證: {ss_res:.4f})")
    print(f"設計矩陣秩 = {rank}, 奇異值 = {np.round(singular_vals, 2)}")
    print(f"決定係數 R^2 = {r2:.4f}")

    # 2. 多元線性迴歸：y = 2*x1 - 1.5*x2 + 0.8*x3 + 5
    X_raw = rng.uniform(-5.0, 5.0, size=(100, 3))
    true_w = np.array([2.0, -1.5, 0.8, 5.0])
    X_multi = np.column_stack([X_raw, np.ones(100)])
    y_multi = X_multi @ true_w + rng.normal(0.0, 0.5, size=100)

    w_hat, _, _, _ = np.linalg.lstsq(X_multi, y_multi, rcond=None)
    print("\n=== 多元線性迴歸 ===")
    print("真實係數：", true_w)
    print("估計係數：", np.round(w_hat, 3))


if __name__ == "__main__":
    main()
