"""範例 054：隨機抽樣與加權抽樣 (`choice`, `replace=True/False`, `p=`)

學習目標：
- 使用 `rng.choice` 從一維陣列或整數範圍中進行隨機抽樣。
- 區分「取後放回（`replace=True`）」與「取後不放回（`replace=False`）」，並實作加權機率抽樣（`p=`）。

重點觀念：
- 預設 `replace=True` 允許重複抽到相同元素；樂透開獎或抽籤不重複需設 `replace=False`。
- `p` 參數指定的機率總和必須等於 1.0，否則會引發 `ValueError`。
- 在現代 `Generator` 中，`rng.choice` 也支援對二維陣列沿 `axis` 抽樣（例如隨機抽出幾筆資料列）。
"""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. 取後不放回抽樣：模擬樂透從 1~49 抽出 6 個不重複號碼
    lottery = np.sort(rng.choice(np.arange(1, 50), size=6, replace=False))
    print("樂透開獎號碼 (不放回):", lottery)

    # 2. 加權機率抽樣：模擬扭蛋稀有度（SSR 2%, SR 18%, R 80%）
    rarities = np.array(["SSR", "SR", "R"])
    probs = np.array([0.02, 0.18, 0.80])
    draws = rng.choice(rarities, size=10_000, replace=True, p=probs)

    print("\n--- 模擬 10,000 次加權抽卡 ---")
    for r, expected_p in zip(rarities, probs):
        actual_p = np.mean(draws == r)
        print(f"{r:>3s}: 實測機率 {actual_p:.4f} (設定 {expected_p:.2f})")

    # 3. 對二維資料表隨機抽取 2 列（axis=0）
    print("\n--- 對二維資料沿 axis=0 隨機抽樣 ---")
    dataset = np.arange(12).reshape(4, 3)
    sampled_rows = rng.choice(dataset, size=2, replace=False, axis=0)
    print("原始資料 (4x3):\n", dataset)
    print("隨機抽出 2 列:\n", sampled_rows)


if __name__ == "__main__":
    main()
