"""範例 059：蒙地卡羅模擬：向量化估算圓周率 π

學習目標：
- 理解蒙地卡羅法（Monte Carlo Method）利用隨機抽樣估計幾何面積與數學常數的原理。
- 運用 NumPy 向量化運算在數十毫秒內完成百萬級隨機撒點模擬。

重點觀念：
- 在單位正方形 `[0, 1) x [0, 1)` 內均勻撒點，落入四分之一單位圓（`x^2 + y^2 <= 1`）的機率為 `π / 4`。
- 因此 `π ≈ 4 * (圓內點數 / 總點數)`；估計誤差約與 `1 / sqrt(N)` 成反比。
"""

import numpy as np


def estimate_pi(rng: np.random.Generator, n_points: int) -> float:
    """以向量化蒙地卡羅法估算圓周率 π。"""
    x = rng.random(n_points)
    y = rng.random(n_points)
    inside_circle = (x * x + y * y) <= 1.0
    return 4.0 * float(np.mean(inside_circle))


def main() -> None:
    rng = np.random.default_rng(42)

    print(f"真實圓周率 np.pi = {np.pi:.6f}\n")
    print(f"{'模擬點數 N':>12s} | {'估算 π':>10s} | {'絕對誤差':>10s}")
    print("-" * 40)

    for n in [1_000, 10_000, 100_000, 1_000_000]:
        pi_est = estimate_pi(rng, n)
        err = abs(pi_est - np.pi)
        print(f"{n:>12,d} | {pi_est:>10.6f} | {err:>10.6f}")


if __name__ == "__main__":
    main()
