"""範例 040：浮點數精度與近似比較 (`isclose`, `allclose`, `isnan`, `isinf`, `isfinite`)

學習目標：
- 了解二進位浮點數（IEEE 754）誤差為何導致 `==` 比較失敗。
- 正確使用 `np.isclose`、`np.allclose` 進行容許誤差比較，以及偵測 `nan` / `inf`。

重點觀念：
- 絕對不要直接用 `==` 比較浮點數計算結果；應改用 `isclose(a, b, rtol=..., atol=...)`。
- `np.nan == np.nan` 永遠為 `False`，偵測缺失值必須使用 `np.isnan()`。
- `np.isfinite()` 可一次過濾掉 `nan`、`+inf` 與 `-inf`。
"""

import numpy as np


def main() -> None:
    # 1. 經典浮點數精度誤差
    a = np.array([0.1 + 0.2, 0.3 * 3, 1.0 - 0.9])
    b = np.array([0.3, 0.9, 0.1])

    print("計算值 a:", a)
    print("期望值 b:", b)
    print("直接相等 (a == b)  :", a == b)
    print("逐元素近似 isclose :", np.isclose(a, b))
    print("整體近似 allclose  :", np.allclose(a, b))

    # 調整容許誤差（相對誤差 rtol、絕對誤差 atol）
    measured = np.array([100.0, 100.05])
    target = np.array([100.0, 100.0])
    print("\n--- 自訂容許誤差 ---")
    print("預設容許度 allclose:", np.allclose(measured, target))
    print("atol=0.1 allclose  :", np.allclose(measured, target, atol=0.1))

    # 2. 特殊浮點值偵測：NaN、Inf、Finite
    print("\n--- 特殊值偵測 ---")
    special = np.array([1.5, np.nan, np.inf, -np.inf, 0.0])
    print("陣列內容:", special)
    print("isnan   :", np.isnan(special))
    print("isinf   :", np.isinf(special))
    print("isfinite:", np.isfinite(special))
    print("過濾出有效有限數值:", special[np.isfinite(special)])

    # 處理含 NaN 的近似比較（equal_nan=True）
    x = np.array([1.0, np.nan])
    y = np.array([1.0, np.nan])
    print("\n含 NaN 時 allclose(equal_nan=False):", np.allclose(x, y, equal_nan=False))
    print("含 NaN 時 allclose(equal_nan=True) :", np.allclose(x, y, equal_nan=True))


if __name__ == "__main__":
    main()
