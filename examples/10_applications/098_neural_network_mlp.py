"""範例 098：用純 NumPy 實作兩層神經網路 (MLP + 反向傳播) 解決 XOR 非線性問題

學習目標：
- 理解為何單層感知器無法解決 XOR 問題，而加入隱藏層與非線性激活函數（tanh / sigmoid）即可學習非線性決策邊界。
- 用純 NumPy 手寫前向傳播（Forward Pass）、二元交叉熵損失（BCE）與反向傳播（Backpropagation）。
- 完整觀察神經網路在 XOR 資料集上從隨機初始化到 100% 準確預測的收斂過程。

重點觀念：
- 輸出層使用 Sigmoid 搭配二元交叉熵損失時，輸出層誤差梯度簡潔地化簡為 `dZ2 = (A2 - y) / N`。
- 隱藏層使用 `tanh` 激活函數，其導數為 `1 - tanh(z)^2`，透過鏈鎖律即可回傳梯度至第一層權重。
- 整個訓練迴圈僅需幾行矩陣運算，展現深度學習框架底層的核心數學原理。
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def main() -> None:
    print("=== 純 NumPy 兩層神經網路 (MLP) 解決 XOR 問題 ===")
    rng = np.random.default_rng(42)

    # 1. XOR 真值表資料集 (4 筆樣本, 2 個特徵)
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])

    # 2. 初始化網路權重：輸入層(2) -> 隱藏層(4, tanh) -> 輸出層(1, sigmoid)
    n_samples = X.shape[0]
    w1 = rng.normal(0.0, 1.0, size=(2, 4))
    b1 = np.zeros((1, 4))
    w2 = rng.normal(0.0, 1.0, size=(4, 1))
    b2 = np.zeros((1, 1))

    lr = 0.5
    epochs = 2000

    # 3. 訓練迴圈（前向傳播 + 反向傳播 + 梯度更新）
    for epoch in range(1, epochs + 1):
        # Forward
        z1 = X @ w1 + b1
        a1 = np.tanh(z1)
        z2 = a1 @ w2 + b2
        a2 = sigmoid(z2)

        # Binary Cross-Entropy Loss
        eps = 1e-12
        loss = -float(np.mean(y * np.log(a2 + eps) + (1.0 - y) * np.log(1.0 - a2 + eps)))

        # Backward (鏈鎖律)
        dz2 = (a2 - y) / n_samples
        dw2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ w2.T
        dz1 = da1 * (1.0 - a1**2)  # tanh 導數
        dw1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient Descent 更新
        w2 -= lr * dw2
        b2 -= lr * db2
        w1 -= lr * dw1
        b1 -= lr * db1

        if epoch in (1, 200, 500, 1000, 2000):
            print(f"  Epoch {epoch:4d} | Loss = {loss:.6f}")

    # 4. 顯示最終預測結果
    final_probs = sigmoid(np.tanh(X @ w1 + b1) @ w2 + b2)
    final_preds = (final_probs >= 0.5).astype(int)
    accuracy = np.mean(final_preds == y.astype(int))

    print("\n--- XOR 最終預測結果 ---")
    for inp, target, prob, pred in zip(X, y, final_probs, final_preds):
        print(f"  輸入 {inp.astype(int)} -> 真實={int(target[0])} | 預測機率={prob[0]:.4f} | 預測類別={int(pred[0])}")
    print(f"分類準確率: {accuracy * 100:.1f}%")


if __name__ == "__main__":
    main()
