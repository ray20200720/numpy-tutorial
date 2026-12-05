"""範例 032：通用函式 (ufuncs)：三角、指數、對數、平方根與絕對值

學習目標：
- 認識 NumPy 通用函式（Universal Functions, ufuncs）的向量化計算優勢。
- 熟悉常見數學 ufunc：三角函式、指數、對數、平方根與絕對值。

重點觀念：
- ufunc 底層以 C 實作，能直接對整個陣列執行高效逐元素運算，避免 Python 迴圈。
- 三角函式輸入單位為弧度（radian），可用 `np.deg2rad` / `np.rad2deg` 轉換。
- `np.expm1` 與 `np.log1p` 在數值接近 0 時比 `exp(x)-1` 與 `log(1+x)` 更精確。
"""

import numpy as np


def main() -> None:
    # 三角函式（角度轉弧度）
    degrees = np.array([0.0, 30.0, 45.0, 60.0, 90.0])
    radians = np.deg2rad(degrees)
    print("角度:", degrees)
    print("sin:", np.round(np.sin(radians), 4))
    print("cos:", np.round(np.cos(radians), 4))
    print("arcsin(sin) 轉回角度:", np.round(np.rad2deg(np.arcsin(np.sin(radians))), 2))

    # 指數與對數
    print("\n--- 指數與對數 ---")
    x = np.array([1.0, 2.0, np.e, 10.0])
    print("x:", np.round(x, 4))
    print("exp(x):", np.round(np.exp(x), 4))
    print("ln(x):", np.round(np.log(x), 4))
    print("log10(x):", np.round(np.log10(x), 4))
    print("log2(x):", np.round(np.log2(x), 4))

    # 極小值精確運算
    tiny = 1e-12
    print(f"\n極小值 x={tiny} 時:")
    print("log(1 + x):", np.log(1.0 + tiny))
    print("log1p(x)  :", np.log1p(tiny))

    # 平方根、立方根與絕對值
    print("\n--- 平方根與絕對值 ---")
    vals = np.array([-9.0, -4.0, 0.0, 4.0, 16.0])
    print("原始陣列:", vals)
    print("絕對值 np.abs:", np.abs(vals))
    print("絕對值開根號 np.sqrt:", np.sqrt(np.abs(vals)))
    print("立方根 np.cbrt (支援負數):", np.round(np.cbrt(vals), 4))


if __name__ == "__main__":
    main()
