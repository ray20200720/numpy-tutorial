"""範例 058：多變量常態分布 (`multivariate_normal`) 與驗證樣本共變異數矩陣

學習目標：
- 使用 `rng.multivariate_normal(mean, cov, size)` 產生具有指定相關性的多維高斯樣本。
- 透過 `np.mean`、`np.cov` 與 `np.corrcoef` 驗證抽樣結果是否逼近設定的母體參數。

重點觀念：
- 共變異數矩陣 `cov` 必須是對稱且半正定（positive semi-definite）矩陣。
- 計算樣本共變異數矩陣時，若樣本形狀為 `(N, D)`（每列一筆樣本），呼叫 `np.cov(samples, rowvar=False)` 才會得到 `(D, D)` 矩陣。
"""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)

    # 設定二維常態分布參數：例如 [身高(cm), 體重(kg)]
    true_mean = np.array([170.0, 65.0])
    # 身高變異數 36 (std=6), 體重變異數 64 (std=8), 共變異數 38.4 (相關係數 r = 38.4 / (6*8) = 0.8)
    true_cov = np.array(
        [
            [36.0, 38.4],
            [38.4, 64.0],
        ]
    )

    n_samples = 20_000
    samples = rng.multivariate_normal(mean=true_mean, cov=true_cov, size=n_samples)
    print("抽樣結果形狀:", samples.shape)
    print("前 3 筆樣本:\n", np.round(samples[:3], 2))

    # 驗證樣本平均與樣本共變異數矩陣
    est_mean = np.mean(samples, axis=0)
    est_cov = np.cov(samples, rowvar=False)
    est_corr = np.corrcoef(samples, rowvar=False)

    print("\n--- 參數驗證 ---")
    print("設定平均:", true_mean)
    print("實測平均:", np.round(est_mean, 3))
    print("\n設定共變異數矩陣:\n", true_cov)
    print("實測共變異數矩陣:\n", np.round(est_cov, 3))
    print("\n實測相關係數矩陣 (理論非對角線為 0.8):\n", np.round(est_corr, 4))


if __name__ == "__main__":
    main()
