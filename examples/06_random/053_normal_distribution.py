"""範例 053：常態分布與標準常態分布 (`normal`, `standard_normal`, 驗證 68-95-99.7 法則)

學習目標：
- 使用 `rng.standard_normal` 與 `rng.normal(loc, scale, size)` 產生常態分布樣本。
- 透過大量抽樣驗證經驗法則（68-95-99.7 法則）：落在平均數 ±1σ、±2σ、±3σ 內的資料比例。

重點觀念：
- `loc` 代表平均數 μ，`scale` 代表標準差 σ（注意是標準差，不是變異數 σ²）。
- 標準常態分布 `Z ~ N(0, 1)` 可透過線性轉換 `X = mu + sigma * Z` 得到任意常態分布 `N(mu, sigma^2)`。
"""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. 標準常態分布 N(0, 1)
    z = rng.standard_normal(size=5)
    print("標準常態分布 N(0, 1) 樣本:", np.round(z, 4))

    # 2. 產生 100,000 筆模擬身高資料：平均 170 cm，標準差 6 cm
    mu, sigma = 170.0, 6.0
    n_samples = 100_000
    heights = rng.normal(loc=mu, scale=sigma, size=n_samples)

    print(f"\n--- 模擬 {n_samples:,} 筆身高 N({mu}, {sigma}^2) ---")
    print(f"樣本平均: {heights.mean():.3f} cm (理論值 {mu})")
    print(f"樣本標準差: {heights.std(ddof=1):.3f} cm (理論值 {sigma})")

    # 3. 驗證 68-95-99.7 經驗法則
    print("\n--- 驗證 68-95-99.7 法則 ---")
    theoretical = {1: 68.27, 2: 95.45, 3: 99.73}
    for k, theo_pct in theoretical.items():
        within_k = np.abs(heights - mu) <= k * sigma
        empirical_pct = np.mean(within_k) * 100
        print(f"±{k}σ 內比例: 實測 {empirical_pct:6.2f}% (理論 {theo_pct:6.2f}%)")


if __name__ == "__main__":
    main()
