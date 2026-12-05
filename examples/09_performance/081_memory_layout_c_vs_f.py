"""範例 081：記憶體佈局：C-order (列優先) 與 F-order (欄優先) 對走訪速度的影響

學習目標：
- 了解陣列在記憶體中的兩種連續儲存順序：C-order（列優先）與 F-order（欄優先）。
- 學會透過 `.flags` 檢查 `C_CONTIGUOUS` 與 `F_CONTIGUOUS` 屬性。
- 觀察不同記憶體佈局在按列或按欄運算時對 CPU 快取命中率與執行速度的影響。

重點觀念：
- NumPy 預設採用 C-order（最後一個軸的資料在記憶體中相鄰），Fortran 與 MATLAB 則採用 F-order（第一個軸相鄰）。
- 沿著記憶體連續方向存取資料能充分利用 CPU 快取線（Cache Line），大幅提升速度。
- 使用 `np.ascontiguousarray` 與 `np.asfortranarray` 可確保陣列符合特定記憶體佈局。
"""

import time
import numpy as np


def main() -> None:
    print("=== 記憶體佈局：C-order vs F-order ===")
    rows, cols = 2000, 2000
    rng = np.random.default_rng(42)
    base = rng.standard_normal((rows, cols))

    arr_c = np.ascontiguousarray(base)
    arr_f = np.asfortranarray(base)

    print(f"陣列形狀: {arr_c.shape}, 元素型別: {arr_c.dtype}")
    print(f"C-order -> C_CONTIGUOUS={arr_c.flags['C_CONTIGUOUS']}, "
          f"F_CONTIGUOUS={arr_c.flags['F_CONTIGUOUS']}, strides={arr_c.strides}")
    print(f"F-order -> C_CONTIGUOUS={arr_f.flags['C_CONTIGUOUS']}, "
          f"F_CONTIGUOUS={arr_f.flags['F_CONTIGUOUS']}, strides={arr_f.strides}")

    # 測試 1：逐列加總（存取每一列的連續元素）
    def bench(label: str, func, repeats: int = 5) -> float:
        best = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            func()
            best = min(best, time.perf_counter() - t0)
        print(f"  {label:<28s}: {best * 1000:6.2f} ms")
        return best

    print("\n--- 測試 1：逐列運算（取每一列切片加總） ---")
    t_c_row = bench("C-order 逐列加總", lambda: sum(arr_c[i, :].sum() for i in range(rows)))
    t_f_row = bench("F-order 逐列加總", lambda: sum(arr_f[i, :].sum() for i in range(rows)))
    print(f"  => 逐列存取時，C-order 約比 F-order 快 {t_f_row / t_c_row:.2f} 倍")

    print("\n--- 測試 2：逐欄運算（取每一欄切片加總） ---")
    t_c_col = bench("C-order 逐欄加總", lambda: sum(arr_c[:, j].sum() for j in range(cols)))
    t_f_col = bench("F-order 逐欄加總", lambda: sum(arr_f[:, j].sum() for j in range(cols)))
    print(f"  => 逐欄存取時，F-order 約比 C-order 快 {t_c_col / t_f_col:.2f} 倍")

    print("\n--- 測試 3：轉置對佈局的影響 ---")
    arr_t = arr_c.T
    print(f"C-order 轉置後 -> C_CONTIGUOUS={arr_t.flags['C_CONTIGUOUS']}, "
          f"F_CONTIGUOUS={arr_t.flags['F_CONTIGUOUS']}, strides={arr_t.strides}")
    print("說明：轉置不會複製資料，只是交換 shape 與 strides，因此 C-order 轉置後變成 F-order！")


if __name__ == "__main__":
    main()
