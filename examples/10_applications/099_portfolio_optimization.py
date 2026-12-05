"""範例 099：金融應用：蒙地卡羅模擬投資組合年化報酬率、波動率與最佳夏普比率 (Sharpe Ratio)

學習目標：
- 學會用現代投資組合理論（Markowitz MPT）的矩陣公式計算投資組合的預期年化報酬率與年化波動率。
- 運用 `rng.dirichlet` 一次產生上萬組總和為 1 的隨機投資組合權重進行蒙地卡羅模擬。
- 利用 `np.einsum` 向量化計算所有組合的風險與夏普比率（Sharpe Ratio），並找出最佳風險調整報酬組合與最小變異數組合。

重點觀念：
- 給定資產預期年化報酬向量 `mu` 與共變異數矩陣 `Sigma`，單一權重 `w` 的組合報酬為 `w @ mu`，組合變異數為 `w @ Sigma @ w`。
- 透過 `np.einsum('ij,jk,ik->i', W, cov, W)` 可一次算出上萬組投資組合的變異數，無需任何 Python 迴圈。
- 夏普比率定義為 `(組合年化報酬率 - 無風險利率) / 組合年化波動率`，衡量每承擔一單位風險所獲得的超額報酬。
"""

import numpy as np


def main() -> None:
    print("=== 金融應用：蒙地卡羅模擬最佳投資組合 (Sharpe Ratio) ===")
    rng = np.random.default_rng(42)

    assets = ["科技股", "大型股", "公債ETF", "黃金ETF"]
    n_assets = len(assets)
    trading_days = 252
    risk_free_rate = 0.02  # 無風險年利率 2%

    # 1. 設定 4 種資產的假設年化預期報酬與年化共變異數矩陣，並模擬 2 年日報酬率
    true_annual_returns = np.array([0.14, 0.10, 0.04, 0.06])
    vols = np.array([0.26, 0.18, 0.06, 0.14])
    corr = np.array(
        [
            [1.00, 0.75, -0.15, 0.05],
            [0.75, 1.00, -0.10, 0.10],
            [-0.15, -0.10, 1.00, 0.25],
            [0.05, 0.10, 0.25, 1.00],
        ]
    )
    true_cov = np.outer(vols, vols) * corr

    # 產生模擬歷史日報酬率 (504 個交易日)
    daily_returns = rng.multivariate_normal(
        mean=true_annual_returns / trading_days,
        cov=true_cov / trading_days,
        size=2 * trading_days,
    )

    # 從歷史日報酬率估計年化報酬與年化共變異數矩陣
    mean_annual = daily_returns.mean(axis=0) * trading_days
    cov_annual = np.cov(daily_returns, rowvar=False) * trading_days

    # 2. 蒙地卡羅產生 20,000 組總和為 1 的非負權重（Dirichlet 分佈）
    n_portfolios = 20_000
    weights = rng.dirichlet(np.ones(n_assets), size=n_portfolios)  # (20000, 4)

    # 3. 全向量化計算所有組合的報酬、波動率與夏普比率
    port_returns = weights @ mean_annual
    port_vars = np.einsum("ij,jk,ik->i", weights, cov_annual, weights)
    port_vols = np.sqrt(port_vars)
    sharpe_ratios = (port_returns - risk_free_rate) / port_vols

    # 4. 找出最大夏普比率組合與最小波動率組合
    best_sharpe_idx = int(np.argmax(sharpe_ratios))
    min_vol_idx = int(np.argmin(port_vols))

    def report(title: str, idx: int) -> None:
        w = weights[idx]
        alloc = ", ".join(f"{name}:{wt * 100:4.1f}%" for name, wt in zip(assets, w))
        print(f"\n【{title}】")
        print(f"  配置權重: {alloc}")
        print(f"  年化報酬: {port_returns[idx] * 100:5.2f}% | "
              f"年化波動: {port_vols[idx] * 100:5.2f}% | "
              f"夏普比率: {sharpe_ratios[idx]:.3f}")

    print(f"模擬投資組合數量: {n_portfolios:,} 組 (無風險利率={risk_free_rate * 100:.1f}%)")
    report("最大夏普比率組合 (Optimal Sharpe)", best_sharpe_idx)
    report("最小風險組合 (Minimum Volatility)", min_vol_idx)


if __name__ == "__main__":
    main()
