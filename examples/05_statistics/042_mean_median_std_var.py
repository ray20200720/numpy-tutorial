"""範例 042：集中趨勢與離散程度 (`mean`, `median`, `std`, `var`, `ddof`, `average` 加權平均)

學習目標：
- 計算平均數、中位數、變異數與標準差，並比較極端值（離群值）對它們的影響。
- 理解 `ddof=0`（母體標準差）與 `ddof=1`（樣本標準差）的差異，以及使用 `np.average` 計算加權平均。

重點觀念：
- NumPy 的 `std` / `var` 預設 `ddof=0`（除以 N，母體）；統計學樣本估計（如 pandas 預設）需設 `ddof=1`（除以 N-1）。
- 中位數（`median`）對極端離群值具有高度抗干擾性（robust）。
"""

import numpy as np


def main() -> None:
    # 薪資資料（含一筆極端高薪離群值）
    salaries = np.array([42, 45, 48, 50, 52, 55, 300], dtype=np.float64)
    print("薪資資料 (千元):", salaries)

    # 集中趨勢
    print("\n--- 集中趨勢 ---")
    print(f"算術平均 mean   : {np.mean(salaries):.2f}")
    print(f"中位數   median : {np.median(salaries):.2f} (不受 300 離群值拉高)")

    # 離散程度：母體 (ddof=0) vs 樣本 (ddof=1)
    normal_data = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
    print("\n--- 變異數與標準差 (ddof 差異) ---")
    print("資料:", normal_data)
    print(f"母體變異數 (ddof=0): {np.var(normal_data, ddof=0):.4f}")
    print(f"樣本變異數 (ddof=1): {np.var(normal_data, ddof=1):.4f}")
    print(f"母體標準差 (ddof=0): {np.std(normal_data, ddof=0):.4f}")
    print(f"樣本標準差 (ddof=1): {np.std(normal_data, ddof=1):.4f}")

    # 加權平均 np.average
    print("\n--- 加權平均 np.average ---")
    exam_scores = np.array([70, 85, 92])  # 平時、期中、期末
    weights = np.array([0.2, 0.3, 0.5])
    weighted_avg = np.average(exam_scores, weights=weights)
    print("各項成績:", exam_scores)
    print("權重比例:", weights)
    print(f"加權總分: {weighted_avg:.2f}")


if __name__ == "__main__":
    main()
