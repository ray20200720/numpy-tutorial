"""範例 086：網格座標生成 (`meshgrid`, `mgrid`, `ogrid`, `sparse=True` 節省記憶體)

學習目標：
- 學會使用 `np.meshgrid` 產生 2D 座標網格，並理解 `indexing='xy'` 與 `indexing='ij'` 的差異。
- 學會使用 `sparse=True` 與 `np.ogrid` 產生開放網格，搭配廣播大幅節省記憶體。
- 比較 `np.mgrid`（密集網格）與 `np.ogrid`（開放網格）在記憶體使用與計算結果上的等價性。

重點觀念：
- 評估二元函數 f(x, y) 時，不需要真的把完整的 `(M, N)` 座標矩陣都展開在記憶體中。
- `meshgrid(..., sparse=True)` 與 `np.ogrid` 只配置形狀 `(M, 1)` 與 `(1, N)` 的陣列，運算時靠廣播自動對齊。
- 笛卡爾座標（影像、繪圖）常用 `indexing='xy'`；矩陣索引（第 i 列、第 j 欄）常用 `indexing='ij'`。
"""

import numpy as np


def main() -> None:
    print("=== 1. np.meshgrid：indexing='xy' vs 'ij' ===")
    x = np.array([0, 1, 2])
    y = np.array([10, 20])

    xx_xy, yy_xy = np.meshgrid(x, y, indexing="xy")
    xx_ij, yy_ij = np.meshgrid(x, y, indexing="ij")

    print(f"x={x}, y={y}")
    print(f"indexing='xy' -> X.shape={xx_xy.shape}, Y.shape={yy_xy.shape}")
    print("X (xy):\n", xx_xy)
    print(f"indexing='ij' -> X.shape={xx_ij.shape}, Y.shape={yy_ij.shape}")
    print("X (ij):\n", xx_ij)

    print("\n=== 2. sparse=True 節省記憶體 ===")
    n = 1000
    xs = np.linspace(-1.0, 1.0, n)
    ys = np.linspace(-1.0, 1.0, n)

    x_dense, y_dense = np.meshgrid(xs, ys, sparse=False)
    x_sparse, y_sparse = np.meshgrid(xs, ys, sparse=True)

    mem_dense = (x_dense.nbytes + y_dense.nbytes) / 1024
    mem_sparse = (x_sparse.nbytes + y_sparse.nbytes) / 1024
    print(f"密集網格 (sparse=False): shapes={x_dense.shape}, {y_dense.shape} | 記憶體={mem_dense:8.1f} KB")
    print(f"稀疏網格 (sparse=True) : shapes={x_sparse.shape}, {y_sparse.shape} | 記憶體={mem_sparse:8.1f} KB")
    print(f"記憶體節省倍數: {mem_dense / mem_sparse:.1f}x")

    # 計算距離原點半徑 r = sqrt(x^2 + y^2)，結果完全相同
    r_dense = np.hypot(x_dense, y_dense)
    r_sparse = np.hypot(x_sparse, y_sparse)
    print(f"計算結果是否完全一致: {np.allclose(r_dense, r_sparse)}")

    print("\n=== 3. np.mgrid 與 np.ogrid 簡潔切片語法 ===")
    # 虛數步長 5j 表示產生 5 個等距點（含端點），類似 linspace
    gy_m, gx_m = np.mgrid[0:1:3j, 0:2:4j]
    gy_o, gx_o = np.ogrid[0:1:3j, 0:2:4j]

    print(f"mgrid 形狀: {gy_m.shape}, {gx_m.shape} | 總位元組={gy_m.nbytes + gx_m.nbytes}")
    print(f"ogrid 形狀: {gy_o.shape}, {gx_o.shape} | 總位元組={gy_o.nbytes + gx_o.nbytes}")

    z_m = gy_m + gx_m
    z_o = gy_o + gx_o
    print("ogrid 透過廣播計算 y + x 的結果:\n", z_o)
    assert np.array_equal(z_m, z_o)


if __name__ == "__main__":
    main()
