"""範例 031：逐元素四則運算、整數除法、餘數與次方

學習目標：
- 掌握 NumPy 陣列的逐元素（element-wise）基本算術運算子與對應函式。
- 了解浮點除法、整數除法（floor division）、餘數與次方運算的行為。

重點觀念：
- NumPy 的運算子（`+`, `-`, `*`, `/`, `//`, `%`, `**`）預設皆為逐元素運算，而非矩陣乘法。
- 除以零在浮點數陣列中會產生 `inf` 或 `nan` 並發出警告，可透過 `np.errstate` 控制。
"""

import numpy as np


def main() -> None:
    a = np.array([10, 20, 30, 40])
    b = np.array([3, 7, 4, 6])

    print("陣列 a:", a)
    print("陣列 b:", b)

    # 基本四則運算
    print("\n--- 基本四則運算 ---")
    print("加法 (a + b):", a + b)
    print("減法 (a - b):", a - b)
    print("乘法 (a * b):", a * b)
    print("浮點除法 (a / b):", np.round(a / b, 4))

    # 整數除法、餘數與次方
    print("\n--- 整數除法、餘數與次方 ---")
    print("整數除法 (a // b):", a // b)
    print("取餘數 (a % b):", a % b)
    print("次方 (b ** 2):", b ** 2)

    # 對應的 NumPy 函式與輸出參數 out（可避免額外記憶體配置）
    out = np.empty_like(a)
    np.add(a, b, out=out)
    print("\n使用 np.add(..., out=out) 的結果:", out)

    # 浮點數除以零的處理
    print("\n--- 除以零的 IEEE 754 行為 ---")
    x = np.array([1.0, -1.0, 0.0])
    y = np.array([0.0, 0.0, 0.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        result = x / y
    print("x / 0.0:", result)


if __name__ == "__main__":
    main()
