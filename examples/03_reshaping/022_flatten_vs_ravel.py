"""範例 022：展平陣列 flatten（copy）與 ravel（view）的差異。

學習目標：
- 使用 `.flatten()` 與 `.ravel()` 將多維陣列展平為一維陣列。
- 清楚分辨兩者在記憶體共用與效能上的差異。

重點觀念：
- `flatten()` 永遠回傳獨立的 **copy**，修改展平結果不會影響原陣列。
- `ravel()` 盡可能回傳 **view**（不複製記憶體，速度較快），修改內容會同步影響原陣列。
"""

import numpy as np


def main() -> None:
    mat = np.array([[1, 2, 3], [4, 5, 6]])
    print("原始 2D 矩陣：\n", mat, "\n")

    # 1. flatten()：永遠回傳 copy
    flat = mat.flatten()
    print("flatten() 結果：", flat)
    print(f"flatten 是否共用記憶體：{np.shares_memory(mat, flat)}")
    flat[0] = 99
    print("修改 flat[0] = 99 後，原矩陣 mat[0, 0] 仍為：", mat[0, 0], "\n")

    # 2. ravel()：盡量回傳 view
    rav = mat.ravel()
    print("ravel() 結果  ：", rav)
    print(f"ravel 是否共用記憶體  ：{np.shares_memory(mat, rav)}")
    rav[0] = 777
    print("修改 rav[0] = 777 後，原矩陣 mat 同步改變：\n", mat, "\n")

    # 3. 支援 order='F' 依欄優先展平
    print("依欄優先展平 mat.ravel(order='F')：", mat.ravel(order="F"))


if __name__ == "__main__":
    main()
