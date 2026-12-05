"""範例 085：破除迷思：`np.vectorize` (本質仍為 Python 迴圈) vs 真正的向量化效能比較

學習目標：
- 破除常見誤解：`np.vectorize` 並不會把 Python 函式編譯成 C 語言向量化運算。
- 比較純 Python 迴圈、`np.vectorize` 與真正 NumPy 向量化（`np.where` / ufunc）的執行速度。
- 了解 `np.vectorize` 的正確用途（提供廣播介面與便利性，而非效能優化）。

重點觀念：
- 官方文件明確指出 `np.vectorize` 主要是為了方便，底層本質仍是 Python 迴圈逐元素呼叫。
- 真正的向量化應使用 NumPy 內建的 C 實作 ufunc、布林遮罩、`np.where` 或 `np.select`。
- 在數十萬筆資料上，真正向量化通常比 `np.vectorize` 快 50 至 200 倍以上。
"""

import time
import numpy as np


def piecewise_scalar(x: float) -> float:
    """純 Python 純量分段函式：負數取 0，0~1 取平方，大於 1 取 2x - 1。"""
    if x < 0.0:
        return 0.0
    if x <= 1.0:
        return x * x
    return 2.0 * x - 1.0


def piecewise_vectorized(arr: np.ndarray) -> np.ndarray:
    """真正的 NumPy 向量化實作，全程在 C 層級完成。"""
    return np.where(arr < 0.0, 0.0, np.where(arr <= 1.0, arr * arr, 2.0 * arr - 1.0))


def main() -> None:
    print("=== 破除迷思：np.vectorize vs 真正向量化 ===")
    n = 100_000
    rng = np.random.default_rng(42)
    data = rng.uniform(-2.0, 3.0, size=n)

    # 1. 純 Python list comprehension
    t0 = time.perf_counter()
    res_py = np.array([piecewise_scalar(float(v)) for v in data])
    t_py = time.perf_counter() - t0

    # 2. np.vectorize 包裝
    vec_func = np.vectorize(piecewise_scalar, otypes=[np.float64])
    t0 = time.perf_counter()
    res_vec = vec_func(data)
    t_vec = time.perf_counter() - t0

    # 3. 真正的 NumPy 向量化 (np.where)
    t0 = time.perf_counter()
    res_np = piecewise_vectorized(data)
    t_np = time.perf_counter() - t0

    # 驗證三種方法結果完全一致
    assert np.allclose(res_py, res_vec)
    assert np.allclose(res_py, res_np)

    print(f"資料筆數: {n:,}")
    print(f"  1. Python 迴圈     : {t_py * 1000:7.2f} ms")
    print(f"  2. np.vectorize    : {t_vec * 1000:7.2f} ms (與 Python 迴圈同級)")
    print(f"  3. 真正 NumPy 向量化: {t_np * 1000:7.2f} ms")
    print(f"\n效能倍率：真正向量化比 np.vectorize 快約 {t_vec / t_np:.1f} 倍！")
    print("結論：追求效能時請改用 ufunc、布林遮罩、np.where 或 np.select，不要依賴 np.vectorize。")


if __name__ == "__main__":
    main()
