"""範例 026：垂直、水平與深度堆疊（vstack、hstack、dstack、column_stack）。

學習目標：
- 熟悉四個語意直覺的陣列堆疊便捷函式：`vstack`、`hstack`、`dstack`、`column_stack`。
- 了解 1D 陣列在這些函式中的對齊行為差異。

重點觀念：
- `vstack` 沿列方向（垂直）堆疊；`hstack` 沿欄方向（水平）串接；`dstack` 沿第 3 軸（深度）堆疊。
- 將多個 1D 特徵向量合併成 2D 表格（每支向量為一欄）時，`np.column_stack` 最直覺。
"""

import numpy as np


def main() -> None:
    x = np.array([1, 2, 3])
    y = np.array([4, 5, 6])
    print(f"一維陣列 x={x}, y={y}\n")

    # 1. vstack：垂直堆疊成 (2, 3)
    vs = np.vstack([x, y])
    print(f"np.vstack([x, y]) -> shape={vs.shape}：\n{vs}\n")

    # 2. hstack：水平串接成 (6,)
    hs = np.hstack([x, y])
    print(f"np.hstack([x, y]) -> shape={hs.shape}：\n{hs}\n")

    # 3. column_stack：將 1D 陣列各自當成欄位併成 (3, 2)
    cs = np.column_stack([x, y])
    print(f"np.column_stack([x, y]) -> shape={cs.shape}：\n{cs}\n")

    # 4. dstack：沿深度軸 (axis=2) 堆疊，常用於合併影像通道 (R, G, B)
    r = np.ones((2, 2), dtype=np.int64)
    g = np.full((2, 2), 2, dtype=np.int64)
    b = np.full((2, 2), 3, dtype=np.int64)
    rgb = np.dstack([r, g, b])
    print(f"np.dstack([r, g, b]) -> shape={rgb.shape}（2x2 的 3 通道陣列）：")
    print("位置 (0, 0) 的 [R, G, B] 值：", rgb[0, 0])


if __name__ == "__main__":
    main()
