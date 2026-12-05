"""範例 030：陣列邊界填充（np.pad 的 constant、edge、reflect、wrap 模式）。

學習目標：
- 使用 `np.pad` 在陣列四周補邊，並控制不同方向的填充寬度 `pad_width`。
- 比較 `constant`、`edge`、`reflect`、`wrap` 四種常見填充模式。

重點觀念：
- 邊界填充廣泛應用於卷積運算（CNN padding）與影像濾波，用來維持輸出尺寸或減少邊緣效應。
- `pad_width` 可傳單一整數（四邊相同），或針對各軸傳入 `(before, after)` 元組。
"""

import numpy as np


def main() -> None:
    arr = np.array([1, 2, 3, 4])
    print("原始 1D 陣列：", arr, "\n")

    # 1. constant：以固定常數填充（預設 0）
    p_const = np.pad(arr, pad_width=2, mode="constant", constant_values=0)
    print("constant (補 0)        ：", p_const)

    # 2. edge：重複最邊緣的數值
    p_edge = np.pad(arr, pad_width=2, mode="edge")
    print("edge     (延伸邊界值)  ：", p_edge)

    # 3. reflect：以邊界為鏡像軸反射（不含邊界本身）
    p_reflect = np.pad(arr, pad_width=2, mode="reflect")
    print("reflect  (鏡像反射)    ：", p_reflect)

    # 4. wrap：將另一端的元素循環包覆過來
    p_wrap = np.pad(arr, pad_width=2, mode="wrap")
    print("wrap     (循環包覆)    ：", p_wrap, "\n")

    # 5. 2D 矩陣非對稱補邊：上下各補 (1, 0)，左右各補 (1, 2)
    mat = np.array([[1, 2], [3, 4]])
    padded_2d = np.pad(mat, pad_width=((1, 0), (1, 2)), mode="constant", constant_values=-1)
    print("原始 2x2 矩陣：\n", mat)
    print("非對稱填充 ((上1, 下0), (左1, 右2))，填入 -1：\n", padded_2d)


if __name__ == "__main__":
    main()
