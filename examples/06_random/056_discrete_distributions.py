"""範例 056：離散機率分布（二項分布 `binomial`、卜瓦松分布 `poisson`、幾何分布 `geometric`）

學習目標：
- 使用 `rng.binomial`、`rng.poisson` 與 `rng.geometric` 模擬常見離散事件。
- 將大量模擬的樣本平均與理論期望值對照，加深機率直覺。

重點觀念：
- 二項分布 `Binomial(n, p)`：n 次獨立試驗中成功的次數，理論期望值為 `n * p`。
- 卜瓦松分布 `Poisson(lam)`：固定時間或空間內隨機事件發生的次數，理論期望值與變異數皆為 `lam`。
- 幾何分布 `Geometric(p)`：進行獨立白努力試驗直到「第一次成功」所需的試驗次數，理論期望值為 `1 / p`。
"""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)
    n_sim = 50_000

    # 1. 二項分布：投擲公正硬幣 10 次出現正面的次數
    n_trials, p_head = 10, 0.5
    binom_samples = rng.binomial(n=n_trials, p=p_head, size=n_sim)
    print("--- 二項分布 Binomial(n=10, p=0.5) ---")
    print(f"實測平均: {binom_samples.mean():.3f} (理論期望值 {n_trials * p_head:.3f})")
    print(f"恰好 5 次正面的實測機率: {np.mean(binom_samples == 5):.4f}")

    # 2. 卜瓦松分布：客服中心每小時平均接到 4.5 通電話
    lam = 4.5
    pois_samples = rng.poisson(lam=lam, size=n_sim)
    print(f"\n--- 卜瓦松分布 Poisson(lam={lam}) ---")
    print(f"實測平均: {pois_samples.mean():.3f}, 實測變異數: {pois_samples.var():.3f} (理論皆為 {lam})")
    print(f"單小時超過 8 通電話的機率: {np.mean(pois_samples > 8):.4f}")

    # 3. 幾何分布：抽獎中獎率 20%，直到首次中獎所需的抽獎次數
    p_win = 0.2
    geom_samples = rng.geometric(p=p_win, size=n_sim)
    print(f"\n--- 幾何分布 Geometric(p={p_win}) ---")
    print(f"實測平均所需次數: {geom_samples.mean():.3f} (理論期望值 {1 / p_win:.3f})")
    print(f"3 次以內中獎的機率: {np.mean(geom_samples <= 3):.4f}")


if __name__ == "__main__":
    main()
