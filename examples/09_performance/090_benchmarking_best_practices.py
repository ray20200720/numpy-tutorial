"""範例 090：NumPy 效能基準測試與常見陷阱（迴圈 append vs 預先配置、view vs copy）

學習目標：
- 掌握正確的微基準測試（Benchmarking）原則：使用 `time.perf_counter()`、暖機與多次取最小/中位數。
- 認識並避開兩大效能殺手：在迴圈內反覆呼叫 `np.append`（O(N²) 複製）與不必要的資料複製。
- 學會用 `np.shares_memory` 與型別大小 (`float32` vs `float64`) 診斷記憶體與速度瓶頸。

重點觀念：
- `np.append` 每次都會配置全新的陣列並複製舊資料，迴圈中累計 N 次會導致 O(N²) 時間複雜度；應改用預先配置 (`np.empty`) 或先用 Python `list.append` 再一次轉換。
- 盡量使用視圖（如切片、`reshape`）而非複製（如 `flatten()` 永遠複製，`ravel()` 優先回傳視圖）。
- 在精度允許的情況下，使用 `float32` 可減半記憶體頻寬需求並加速向量運算。
"""

import time
import numpy as np


def measure(func, repeats: int = 5) -> float:
    """暖機一次後重複執行並回傳最佳耗時（毫秒）。"""
    func()  # 暖機
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func()
        times.append((time.perf_counter() - t0) * 1000.0)
    return min(times)


def main() -> None:
    print("=== 陷阱 1：迴圈中使用 np.append vs 預先配置 ===")
    n = 3000

    def bad_np_append() -> np.ndarray:
        arr = np.empty(0, dtype=np.float64)
        for i in range(n):
            arr = np.append(arr, float(i * i))
        return arr

    def good_list_then_array() -> np.ndarray:
        buf = []
        for i in range(n):
            buf.append(float(i * i))
        return np.array(buf, dtype=np.float64)

    def good_prealloc() -> np.ndarray:
        arr = np.empty(n, dtype=np.float64)
        for i in range(n):
            arr[i] = float(i * i)
        return arr

    def best_vectorized() -> np.ndarray:
        arr = np.arange(n, dtype=np.float64)
        return arr * arr

    t_append = measure(bad_np_append, repeats=3)
    t_list = measure(good_list_then_array, repeats=5)
    t_prealloc = measure(good_prealloc, repeats=5)
    t_vec = measure(best_vectorized, repeats=10)

    print(f"建立 {n} 個元素的陣列：")
    print(f"  1. 迴圈 np.append (最差 O(N²)): {t_append:7.3f} ms")
    print(f"  2. list.append 再轉 ndarray   : {t_list:7.3f} ms")
    print(f"  3. np.empty 預先配置          : {t_prealloc:7.3f} ms")
    print(f"  4. 全向量化 arange ** 2       : {t_vec:7.3f} ms (比 np.append 快 {t_append / t_vec:.0f}x)")

    print("\n=== 陷阱 2：ravel() (視圖) vs flatten() (複製) ===")
    mat = np.ones((1000, 1000), dtype=np.float64)
    v_ravel = mat.ravel()
    v_flatten = mat.flatten()
    print(f"ravel()   共享記憶體={np.shares_memory(mat, v_ravel)} | 耗時={measure(mat.ravel):.4f} ms")
    print(f"flatten() 共享記憶體={np.shares_memory(mat, v_flatten)} | 耗時={measure(mat.flatten):.4f} ms")

    print("\n=== 陷阱 3：資料型別對記憶體頻寬與速度的影響 (float64 vs float32) ===")
    rng = np.random.default_rng(42)
    a64 = rng.standard_normal(2_000_000, dtype=np.float64)
    a32 = a64.astype(np.float32)

    t64 = measure(lambda: np.sin(a64) + a64 * 0.5)
    t32 = measure(lambda: np.sin(a32) + a32 * np.float32(0.5))
    print(f"float64 ({a64.nbytes / 1e6:.1f} MB): {t64:.2f} ms")
    print(f"float32 ({a32.nbytes / 1e6:.1f} MB): {t32:.2f} ms (加速 {t64 / t32:.2f}x)")


if __name__ == "__main__":
    main()
