"""範例 005：使用 logspace 與 geomspace 建立對數與等比數列。

學習目標：
- 使用 `np.logspace` 以「指數範圍」建立對數刻度數列。
- 使用 `np.geomspace` 以「實際起訖值」建立等比數列。

重點觀念：
- `logspace(start, stop, num, base=10.0)` 產生的是 `base**start` 到 `base**stop`。
- `geomspace(start, stop, num)` 直接指定起點與終點數值，在建立超參數網格（如學習率）時非常直覺。
"""

import numpy as np


def main() -> None:
    # 1. np.logspace：預設底數 base=10，範圍為 10^0 到 10^3 共 4 個點
    log10_arr = np.logspace(0, 3, num=4)
    print("np.logspace(0, 3, num=4)（10^0 ~ 10^3）：")
    print(log10_arr, "\n")

    # 2. 自訂底數 base=2，例如產生 2^0 到 2^4
    log2_arr = np.logspace(0, 4, num=5, base=2.0)
    print("np.logspace(0, 4, num=5, base=2.0)（2^0 ~ 2^4）：")
    print(log2_arr, "\n")

    # 3. np.geomspace：直接以起點與終點產生等比數列
    geom_arr = np.geomspace(1, 1000, num=4)
    print("np.geomspace(1, 1000, num=4)：")
    print(geom_arr, "\n")

    # 4. 實務應用：機器學習常見的學習率 (learning rate) 對數搜尋範圍
    learning_rates = np.geomspace(1e-4, 1e-1, num=4)
    print("學習率候選值 (1e-4 到 1e-1)：")
    print(learning_rates)

    # 驗證 logspace 與 geomspace 結果一致
    same = np.allclose(np.logspace(-4, -1, 4), learning_rates)
    print(f"\nlogspace(-4, -1, 4) 與 geomspace(1e-4, 1e-1, 4) 是否一致：{same}")


if __name__ == "__main__":
    main()
