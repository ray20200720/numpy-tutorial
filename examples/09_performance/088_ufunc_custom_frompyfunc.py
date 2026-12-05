"""範例 088：進階技巧：`apply_along_axis` 與 `frompyfunc` 適用時機與限制

學習目標：
- 學會使用 `np.apply_along_axis` 沿著指定軸套用自訂 1D 函式，並了解其效能限制。
- 學會使用 `np.frompyfunc` 將任意 Python 純量函式包裝成支援廣播與 `reduce`/`accumulate` 的 ufunc。
- 明確辨識何時該用這些輔助函式，何時應改寫為純 NumPy 向量化運算。

重點觀念：
- `np.apply_along_axis` 底層仍是對每個切片執行 Python 迴圈，適合「無法輕易向量化」或「資料量小但邏輯複雜」的場合。
- `np.frompyfunc(func, nin, nout)` 回傳的 ufunc 輸出型別固定為 `dtype=object`，雖然支援 `.outer()`、`.accumulate()` 等方法，但運算速度仍受限於 Python 直譯器。
- 若任務能用內建向量化函式完成，效能會遠高於兩者。
"""

import time
import numpy as np


def trimmed_mean_1d(arr: np.ndarray) -> float:
    """移除最大值與最小值後的修剪平均（示範 1D 自訂統計函式）。"""
    if arr.size <= 2:
        return float(arr.mean())
    return float((arr.sum() - arr.min() - arr.max()) / (arr.size - 2))


def main() -> None:
    print("=== 1. np.apply_along_axis：沿著指定軸套用 1D 函式 ===")
    rng = np.random.default_rng(42)
    scores = rng.integers(50, 100, size=(4, 6))
    print("4 位選手、6 位評審的分數:\n", scores)

    # 沿著 axis=1（每位選手）計算去掉最高與最低分後的平均
    res_apply = np.apply_along_axis(trimmed_mean_1d, axis=1, arr=scores)
    # 對應的真正向量化寫法
    res_vec = (scores.sum(axis=1) - scores.min(axis=1) - scores.max(axis=1)) / (scores.shape[1] - 2)

    print("apply_along_axis 結果:", np.round(res_apply, 2))
    print("向量化寫法結果       :", np.round(res_vec, 2))
    assert np.allclose(res_apply, res_vec)

    # 大量列數時的效能比較
    big = rng.standard_normal((5000, 20))
    t0 = time.perf_counter()
    _ = np.apply_along_axis(trimmed_mean_1d, axis=1, arr=big)
    t_apply = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = (big.sum(axis=1) - big.min(axis=1) - big.max(axis=1)) / (big.shape[1] - 2)
    t_vec = time.perf_counter() - t0
    print(f"\n效能比較 (5000 x 20): apply_along_axis={t_apply * 1000:.2f} ms vs 向量化={t_vec * 1000:.2f} ms "
          f"(快 {t_apply / t_vec:.1f}x)")

    print("\n=== 2. np.frompyfunc：建立自訂 ufunc 並使用 outer / accumulate ===")
    # 範例：定義一個結合兩個數字的運算 (a + b) % 10
    def mod10_add(a: int, b: int) -> int:
        return (a + b) % 10

    ufunc_mod10 = np.frompyfunc(mod10_add, 2, 1)
    x = np.array([2, 5, 8])
    y = np.array([1, 4, 7])

    out_direct = ufunc_mod10(x, y)
    print(f"frompyfunc 直接呼叫: {out_direct}, dtype={out_direct.dtype} (固定為 object)")
    print("支援 ufunc.outer 外積表:\n", ufunc_mod10.outer(x, y).astype(int))
    print("支援 ufunc.accumulate 累積運算:", ufunc_mod10.accumulate(x).astype(int))
    print("提醒：frompyfunc 適合原型開發或操作自訂 Python 物件，數值密集運算仍應使用內建向量化！")


if __name__ == "__main__":
    main()
