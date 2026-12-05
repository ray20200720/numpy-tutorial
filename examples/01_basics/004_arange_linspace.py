"""範例 004：使用 arange 與 linspace 建立數列。

學習目標：
- 使用 `np.arange` 依「步長 (step)」產生等差數列。
- 使用 `np.linspace` 依「元素個數 (num)」產生均勻分布數列，並了解 `endpoint` 與 `retstep`。

重點觀念：
- `arange` 的區間為半開區間 `[start, stop)`，浮點步長容易因精度誤差導致長度不穩定。
- 需要精確控制點數或浮點區間時，優先使用 `linspace`。
"""

import numpy as np


def main() -> None:
    # 1. np.arange(start, stop, step) -> 不包含 stop
    a1 = np.arange(10)
    a2 = np.arange(2, 12, 2)
    print("np.arange(10)       :", a1)
    print("np.arange(2, 12, 2) :", a2)

    # 浮點數步長（實務上較建議用 linspace）
    a_float = np.arange(0.0, 1.0, 0.25)
    print("np.arange(0, 1, 0.25):", a_float, "\n")

    # 2. np.linspace(start, stop, num) -> 預設包含 stop (endpoint=True)
    l1 = np.linspace(0, 1, 5)
    print("np.linspace(0, 1, 5)（含終點）：")
    print(l1)

    # 3. endpoint=False：排除終點，常用於週期性角度（例如 0 到 2π）
    l2 = np.linspace(0, 1, 5, endpoint=False)
    print("\nnp.linspace(0, 1, 5, endpoint=False)（不含終點）：")
    print(l2)

    # 4. retstep=True：同時回傳陣列與相鄰元素的間距
    values, step = np.linspace(0, 10, 6, retstep=True)
    print(f"\nretstep=True -> 陣列：{values}，步長：{step}")


if __name__ == "__main__":
    main()
