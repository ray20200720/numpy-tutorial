"""範例 043：百分位數、四分位數與全距 (`percentile`, `quantile`, `np.ptp`)

學習目標：
- 使用 `np.percentile` 與 `np.quantile` 計算資料的分布位置與四分位距（IQR）。
- 使用 NumPy 2.x 推薦的 `np.ptp(a)` 計算全距（Peak-to-Peak = max - min）。

重點觀念：
- `percentile` 接受 0~100 的百分比，`quantile` 接受 0.0~1.0 的分位數，兩者數學定義一致。
- 四分位距 `IQR = Q3 - Q1` 常用於盒鬚圖與異常值偵測（超出 `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]`）。
- 在 NumPy 2.0+ 中，`ndarray.ptp()` 方法已移除，必須改用函式 `np.ptp(arr)`。
"""

import numpy as np


def main() -> None:
    # 模擬 API 回應時間（毫秒），含一筆異常延遲
    latencies = np.array([12, 15, 18, 20, 22, 24, 25, 28, 30, 35, 120], dtype=np.float64)
    print("API 延遲 (ms):", latencies)

    # 百分位數：P50, P90, P95, P99
    p50, p90, p95, p99 = np.percentile(latencies, [50, 90, 95, 99])
    print("\n--- 百分位數 ---")
    print(f"P50={p50:.1f}, P90={p90:.1f}, P95={p95:.1f}, P99={p99:.1f}")

    # 四分位數與 IQR 異常值偵測
    q1, q2, q3 = np.quantile(latencies, [0.25, 0.50, 0.75])
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    outliers = latencies[latencies > upper_fence]

    print("\n--- 四分位數與異常值偵測 ---")
    print(f"Q1={q1:.2f}, Q2={q2:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}")
    print(f"上界門檻 (Q3 + 1.5*IQR) = {upper_fence:.2f}")
    print("偵測到的異常值:", outliers)

    # 全距 np.ptp (NumPy 2.x 寫法)
    print("\n--- 全距 np.ptp ---")
    matrix = np.array([[10, 50, 30], [20, 25, 80]])
    print("矩陣:\n", matrix)
    print("整體全距 np.ptp(matrix):", np.ptp(matrix))
    print("各欄全距 (axis=0)     :", np.ptp(matrix, axis=0))


if __name__ == "__main__":
    main()
