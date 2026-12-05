"""範例 052：均勻分布與隨機整數 (`random`, `uniform`, `integers`)

學習目標：
- 使用 `rng.random` 產生 `[0.0, 1.0)` 的連續均勻浮點數。
- 使用 `rng.uniform` 產生任意區間 `[low, high)` 的均勻浮點數，以及用 `rng.integers` 產生隨機整數。

重點觀念：
- 現代 API 中使用 `rng.integers(low, high)` 取代舊版 `randint`，且可設定 `endpoint=True` 包含上界 `high`。
- `rng.uniform` 與 `rng.integers` 的 `low`、`high` 皆支援陣列輸入（廣播），可一次對不同欄位指定不同上下界。
"""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. [0.0, 1.0) 標準均勻分布
    u01 = rng.random(size=(2, 3))
    print("rng.random((2, 3)) [0, 1):\n", np.round(u01, 4))

    # 2. 指定區間 [low, high) 連續均勻分布
    temps = rng.uniform(low=20.0, high=35.0, size=5)
    print("\n模擬溫度 uniform(20, 35):", np.round(temps, 2))

    # 3. 隨機整數：預設半開區間 [low, high)，設定 endpoint=True 改為閉區間 [low, high]
    dice_half_open = rng.integers(1, 7, size=10)
    dice_closed = rng.integers(1, 6, size=10, endpoint=True)
    print("\n--- 擲骰子 (1~6) ---")
    print("integers(1, 7)              :", dice_half_open)
    print("integers(1, 6, endpoint=True):", dice_closed)

    # 4. 利用廣播：每欄使用不同的上下界產生隨機整數
    print("\n--- 廣播不同上下界（3 筆樣本 x 3 欄位）---")
    lows = np.array([18, 30, 600])     # 年齡下界、薪資下界、信用分下界
    highs = np.array([65, 150, 850])   # 年齡上界、薪資上界、信用分上界
    synthetic = rng.integers(lows, highs, size=(3, 3))
    print("合成資料 [年齡, 薪資, 信用分]:\n", synthetic)


if __name__ == "__main__":
    main()
