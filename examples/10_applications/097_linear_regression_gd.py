"""範例 097：用純 NumPy 實作梯度下降法 (Gradient Descent) 線性迴歸並與解析解比較

學習目標：
- 理解均方誤差（MSE）損失函數與梯度推導，並以向量化方式實作批次梯度下降法（Batch Gradient Descent）。
- 觀察學習率與迭代過程中的損失值收斂趨勢。
- 將梯度下降求得的權重與正規方程／最小平方法解析解（`np.linalg.lstsq`）進行精確度對照。

重點觀念：
- 線性迴歸模型為 `y_hat = X @ w + b`，對 MSE 損失求偏微分可得梯度：
  `grad_w = (2 / N) * X.T @ (y_hat - y)`，`grad_b = (2 / N) * sum(y_hat - y)`。
- 當資料量適中時，可直接用 `np.linalg.lstsq` 求精確解析解；當資料量龐大或無法一次載入記憶體時，梯度下降法更具擴充性。
- 計算決定係數 R² 可用來衡量模型對目標變異量的解釋能力。
"""

import numpy as np


def main() -> None:
    print("=== 純 NumPy 線性迴歸：梯度下降法 vs 解析解 ===")
    rng = np.random.default_rng(42)

    # 1. 生成多特徵線性資料：y = 3.5*x1 - 2.0*x2 + 1.2*x3 + 4.0 + noise
    n_samples, n_features = 500, 3
    X = rng.standard_normal((n_samples, n_features))
    true_w = np.array([3.5, -2.0, 1.2])
    true_b = 4.0
    y = X @ true_w + true_b + rng.normal(0.0, 0.5, size=n_samples)

    # 2. 批次梯度下降法 (Batch Gradient Descent)
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    lr = 0.1
    epochs = 200

    print("梯度下降訓練過程:")
    for epoch in range(1, epochs + 1):
        y_pred = X @ w + b
        error = y_pred - y
        mse = float(np.mean(error**2))

        grad_w = (2.0 / n_samples) * (X.T @ error)
        grad_b = (2.0 / n_samples) * float(np.sum(error))

        w -= lr * grad_w
        b -= lr * grad_b

        if epoch in (1, 10, 50, 100, 200):
            print(f"  Epoch {epoch:3d} | MSE = {mse:.6f}")

    # 3. 最小平方法解析解 (np.linalg.lstsq)
    X_aug = np.column_stack([X, np.ones(n_samples)])
    theta_closed, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    w_closed, b_closed = theta_closed[:-1], float(theta_closed[-1])

    # 4. 計算決定係數 R² 並比較參數
    y_pred_gd = X @ w + b
    ss_res = np.sum((y - y_pred_gd) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot

    print("\n--- 參數估計結果比較 ---")
    print(f"真實參數   : w = {true_w}, b = {true_b:.4f}")
    print(f"梯度下降解 : w = {np.round(w, 4)}, b = {b:.4f}")
    print(f"解析解lstsq: w = {np.round(w_closed, 4)}, b = {b_closed:.4f}")
    print(f"兩者最大差異: {max(np.max(np.abs(w - w_closed)), abs(b - b_closed)):.2e}")
    print(f"模型 R² 分數: {r2:.5f}")


if __name__ == "__main__":
    main()
