"""範例 011：一維陣列的索引、負索引與切片。

學習目標：
- 熟悉正向索引、負向索引與 `start:stop:step` 切片語法。
- 學會使用切片反轉陣列與進行批次賦值。

重點觀念：
- 索引從 0 開始；負索引 `-1` 代表最後一個元素。
- 切片範圍為半開區間 `[start, stop)`，且回傳原陣列的 view。
"""

import numpy as np


def main() -> None:
    arr = np.arange(10, 100, 10)  # [10, 20, 30, 40, 50, 60, 70, 80, 90]
    print("原始陣列：", arr)

    # 1. 單一元素索引（正向與負向）
    print(f"\n第 0 個元素 arr[0]  ：{arr[0]}")
    print(f"第 3 個元素 arr[3]  ：{arr[3]}")
    print(f"最後一個   arr[-1]  ：{arr[-1]}")
    print(f"倒數第二個 arr[-2]  ：{arr[-2]}")

    # 2. 切片語法 arr[start:stop:step]
    print(f"\narr[2:6]   （索引 2 到 5）     ：{arr[2:6]}")
    print(f"arr[:4]    （從頭到索引 3）    ：{arr[:4]}")
    print(f"arr[5:]    （從索引 5 到結尾） ：{arr[5:]}")
    print(f"arr[::2]   （每隔 2 個取一個） ：{arr[::2]}")
    print(f"arr[1::2]  （奇數索引元素）    ：{arr[1::2]}")

    # 3. 負步長反轉陣列
    print(f"\narr[::-1]  （完整反轉）        ：{arr[::-1]}")
    print(f"arr[6:1:-2]（反向跳躍切片）    ：{arr[6:1:-2]}")

    # 4. 透過切片直接對多個元素批次賦值
    arr_copy = arr.copy()
    arr_copy[2:5] = 0
    print(f"\n將索引 2~4 設為 0 後：{arr_copy}")


if __name__ == "__main__":
    main()
