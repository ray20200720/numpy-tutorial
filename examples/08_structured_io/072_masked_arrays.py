"""範例 072：遮罩陣列 (np.ma) 處理無效或缺失資料

學習目標：
- 使用 `np.ma.masked_array` 與條件遮罩函式標記缺失值或異常值。
- 了解遮罩陣列在統計運算中如何自動忽略被遮罩的元素。
- 使用 `filled()` 填補缺值與 `compressed()` 取出所有有效資料。

重點觀念：
- 遮罩陣列包含 `data` 與布林 `mask`（`True` 表示「無效／要遮蔽」）。
- 與 `np.nan` 不同，`np.ma` 同樣支援整數型別陣列，且不破壞原始資料。
- 常見快速建構函式：`masked_invalid`、`masked_less`、`masked_outside`、`masked_equal`。
"""

import numpy as np


def main() -> None:
    # 1. 手動指定遮罩（例如感測器斷線回傳 -999）
    temps = np.array([23.5, 24.1, -999.0, 25.0, -999.0, 22.8])
    m_temps = np.ma.masked_equal(temps, -999.0)

    print("=== 使用 masked_equal 遮蔽異常值 (-999) ===")
    print("遮罩陣列：", m_temps)
    print("遮罩布林：", m_temps.mask)
    print(f"未遮蔽直接平均：{temps.mean():.2f}")
    print(f"遮罩後有效平均：{m_temps.mean():.2f}（有效筆數：{m_temps.count()}）")

    # 2. 處理含 NaN 與 Inf 的浮點資料
    raw = np.array([10.0, np.nan, 20.0, np.inf, 30.0, -5.0])
    m_valid = np.ma.masked_invalid(raw)
    # 進一步遮蔽負值
    m_valid = np.ma.masked_less(m_valid, 0.0)

    print("\n=== 遮蔽 NaN / Inf 與負值 ===")
    print("結果：", m_valid)
    print("總和：", m_valid.sum(), "平均值：", m_valid.mean())

    # 3. 取出有效值 (compressed) 與填補缺失值 (filled)
    valid_only = m_temps.compressed()
    filled_mean = m_temps.filled(fill_value=round(float(m_temps.mean()), 2))

    print("\n=== compressed 與 filled ===")
    print("僅保留有效值 (1D ndarray)：", valid_only)
    print("以平均值填補後：", filled_mean)


if __name__ == "__main__":
    main()
