"""範例 044：累積和、累積積、差分與數值梯度 (`cumsum`, `cumprod`, `diff`, `gradient`)

學習目標：
- 使用 `cumsum` 與 `cumprod` 計算時間序列的累積收益與複利成長。
- 使用 `diff`（離散差分）與 `gradient`（中央差分數值微分）分析資料變化率。

重點觀念：
- `np.diff(a, n=1)` 會使陣列長度減少 `n`，因為計算的是相鄰兩項之差 `a[i+1] - a[i]`。
- `np.gradient(a)` 內部使用二階中央差分、邊界使用一階差分，輸出與原陣列等長。
"""

import numpy as np


def main() -> None:
    # 1. cumsum：每日現金流轉為累積結餘
    daily_cashflow = np.array([100, -30, 50, -20, 80])
    balance = np.cumsum(daily_cashflow)
    print("每日現金流:", daily_cashflow)
    print("累積結餘 (cumsum):", balance)

    # 2. cumprod：計算多期複利成長倍數
    print("\n--- 複利成長 (cumprod) ---")
    monthly_returns = np.array([0.02, -0.01, 0.03, 0.015])  # 月報酬率
    growth_factors = np.cumprod(1.0 + monthly_returns)
    print("月報酬率:", monthly_returns)
    print("累積成長倍數:", np.round(growth_factors, 4))

    # 3. diff：一階與二階差分（速度與加速度概念）
    print("\n--- 離散差分 (diff) ---")
    positions = np.array([0, 2, 6, 12, 20, 30])  # s(t) = t^2 + t
    velocity = np.diff(positions, n=1)
    accel = np.diff(positions, n=2)
    print("位置 s(t):", positions)
    print("一階差分 (速度):", velocity)
    print("二階差分 (加速度):", accel)

    # 4. gradient：估算函數 y = x^2 的導數 y' = 2x
    print("\n--- 數值梯度 (gradient) ---")
    x = np.linspace(0.0, 4.0, 5)  # [0, 1, 2, 3, 4]
    y = x ** 2
    dy_dx = np.gradient(y, x)
    print("x     :", x)
    print("y=x^2 :", y)
    print("數值導數 gradient(y, x):", dy_dx)
    print("解析導數 2x            :", 2 * x)


if __name__ == "__main__":
    main()
