"""範例 087：零拷貝廣播視圖 (`broadcast_to`, `broadcast_arrays`, `broadcast_shapes`)

學習目標：
- 理解廣播（Broadcasting）在底層如何透過將 `stride` 設為 `0` 來實現零拷貝擴展。
- 學會使用 `np.broadcast_to`、`np.broadcast_arrays` 與 `np.broadcast_shapes` 明確管理形狀。
- 比較 `np.broadcast_to`（零拷貝視圖）與 `np.tile`（實體複製）在記憶體消耗上的巨大差異。

重點觀念：
- 當某個軸的 stride 為 0 時，沿著該軸移動不會改變記憶體位址，就能「重複」讀取同一份資料。
- `np.broadcast_to` 回傳唯讀視圖（`WRITEABLE=False`），防止寫入單一位置時意外污染所有重複的格位。
- `np.broadcast_shapes` 可在不建立任何實際陣列的情況下，預先檢查多組形狀是否相容並推導輸出形狀。
"""

import numpy as np


def main() -> None:
    print("=== 1. broadcast_to 與 stride=0 的零拷貝原理 ===")
    row = np.array([10, 20, 30], dtype=np.int64)
    view_2d = np.broadcast_to(row, (4, 3))

    print(f"原始一維陣列: shape={row.shape}, strides={row.strides}")
    print(f"廣播視圖    : shape={view_2d.shape}, strides={view_2d.strides}")
    print(f"共享記憶體={np.shares_memory(row, view_2d)}, 可寫入={view_2d.flags['WRITEABLE']}")
    print("view_2d 內容:\n", view_2d)

    # 比較 broadcast_to 與 np.tile 的底層記憶體配置
    n = 10_000
    vec = np.arange(n, dtype=np.float64)
    bcast = np.broadcast_to(vec, (1000, n))
    tiled = np.tile(vec, (1000, 1))
    print(f"\n大陣列比較 (1000 x {n}):")
    print(f"  np.broadcast_to 實際底層資料大小: {vec.nbytes / 1024:.1f} KB (零拷貝)")
    print(f"  np.tile         實際底層資料大小: {tiled.nbytes / (1024 * 1024):.1f} MB (實體複製)")
    assert np.array_equal(bcast[0], tiled[0])

    print("\n=== 2. broadcast_arrays：將多個陣列對齊至共同形狀 ===")
    a = np.array([[1], [2], [3]])  # shape (3, 1)
    b = np.array([10, 20, 30, 40])  # shape (4,)
    ba, bb = np.broadcast_arrays(a, b)
    print(f"原始形狀: a={a.shape}, b={b.shape}")
    print(f"對齊形狀: ba={ba.shape} (strides={ba.strides}), bb={bb.shape} (strides={bb.strides})")
    print("ba + bb:\n", ba + bb)

    print("\n=== 3. broadcast_shapes：不配置陣列直接檢查形狀相容性 ===")
    valid_shape = np.broadcast_shapes((2, 1, 5), (3, 5), (1,))
    print(f"broadcast_shapes((2, 1, 5), (3, 5), (1,)) -> {valid_shape}")

    try:
        np.broadcast_shapes((2, 3), (4, 3))
    except ValueError as exc:
        print(f"不相容形狀 (2, 3) 與 (4, 3) 會拋出 ValueError: {exc}")


if __name__ == "__main__":
    main()
