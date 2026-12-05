"""範例 007：建立同形狀陣列（zeros_like、ones_like、full_like、empty_like）。

學習目標：
- 使用 `*_like` 系列函式，依據既有陣列的 `shape` 與 `dtype` 建立新陣列。
- 了解如何在需要時覆寫 `dtype`。

重點觀念：
- `zeros_like(a)` 等價於 `zeros(a.shape, dtype=a.dtype)`，但寫法更簡潔且不易出錯。
- 在實作遮罩（mask）、梯度暫存區或輸出緩衝區時非常實用。
"""

import numpy as np


def main() -> None:
    template = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int32)
    print(f"範本陣列（shape={template.shape}, dtype={template.dtype}）：")
    print(template, "\n")

    # 1. zeros_like：同形狀與同型別，全為 0
    z = np.zeros_like(template)
    print(f"zeros_like（dtype={z.dtype}）：\n{z}\n")

    # 2. ones_like：同形狀，也可透過 dtype 覆寫型別
    o = np.ones_like(template, dtype=np.float64)
    print(f"ones_like(dtype=float64)（dtype={o.dtype}）：\n{o}\n")

    # 3. full_like：同形狀與同型別，填入指定常數
    f = np.full_like(template, fill_value=-1)
    print(f"full_like(fill_value=-1)（dtype={f.dtype}）：\n{f}\n")

    # 4. empty_like：配置同形狀緩衝區後再寫入計算結果
    buf = np.empty_like(template)
    buf[:] = template * 2
    print(f"empty_like 寫入 template * 2 後（dtype={buf.dtype}）：\n{buf}")


if __name__ == "__main__":
    main()
