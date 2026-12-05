"""範例 057：連續機率分布（指數 `exponential`、Gamma `gamma`、Beta `beta`、卡方 `chisquare`）

學習目標：
- 使用現代 `Generator` 抽樣常見連續機率分布，並了解各自的應用場景。
- 驗證各分布的樣本均值與理論期望值的一致性。

重點觀念：
- 指數分布 `exponential(scale)`：描述事件間隔等待時間（平均等待時間 = `scale = 1/λ`）。
- Gamma 分布 `gamma(shape, scale)`：常描述多個獨立指數等待時間的總和，期望值 `shape * scale`。
- Beta 分布 `beta(a, b)`：數值落在 `[0, 1]`，常用於貝氏統計中表示機率的先驗/後驗分布，期望值 `a / (a + b)`。
- 卡方分布 `chisquare(df)`：自由度為 `df` 的標準常態平方和，期望值為 `df`。
"""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)
    n_sim = 50_000

    # 1. 指數分布：模擬平均等待時間為 5 分鐘的顧客到店間隔
    scale = 5.0
    exp_s = rng.exponential(scale=scale, size=n_sim)
    print(f"指數分布 Exponential(scale={scale}):")
    print(f"  實測平均 {exp_s.mean():.3f} (理論 {scale:.3f})")

    # 2. Gamma 分布：shape=3, scale=2
    shape, g_scale = 3.0, 2.0
    gamma_s = rng.gamma(shape=shape, scale=g_scale, size=n_sim)
    print(f"\nGamma 分布 Gamma(shape={shape}, scale={g_scale}):")
    print(f"  實測平均 {gamma_s.mean():.3f} (理論 {shape * g_scale:.3f})")

    # 3. Beta 分布：模擬點擊率 (CTR) 後驗分布（例如 20 次點擊、80 次未點擊）
    a, b = 20.0, 80.0
    beta_s = rng.beta(a=a, b=b, size=n_sim)
    print(f"\nBeta 分布 Beta(a={a}, b={b}):")
    print(f"  實測平均 {beta_s.mean():.4f} (理論 {a / (a + b):.4f})")
    print(f"  95% 區間: [{np.percentile(beta_s, 2.5):.4f}, {np.percentile(beta_s, 97.5):.4f}]")

    # 4. 卡方分布：df=4
    df = 4
    chi2_s = rng.chisquare(df=df, size=n_sim)
    print(f"\n卡方分布 Chi-square(df={df}):")
    print(f"  實測平均 {chi2_s.mean():.3f} (理論 {df:.3f})")


if __name__ == "__main__":
    main()
