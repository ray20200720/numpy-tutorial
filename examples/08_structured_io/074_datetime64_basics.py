"""範例 074：日期時間型別 datetime64 與 timedelta64 運算

學習目標：
- 建立不同時間精度（年、月、日、時、分、秒）的 `np.datetime64` 陣列。
- 使用 `np.timedelta64` 進行日期加減、時間差計算與單位轉換。
- 使用 `np.arange` 產生等間距日期時間序列並處理缺失日期 `NaT`。

重點觀念：
- `datetime64` 以 64 位元整數儲存時間點，支援 ISO 8601 格式字串直接建立。
- 兩個 `datetime64` 相減會得到 `timedelta64`，可用 `astype("timedelta64[h]")` 轉換單位。
- 時間型別的缺失值為 `np.datetime64("NaT")`（Not a Time），可用 `np.isnat` 檢查。
"""

import numpy as np


def main() -> None:
    # 1. 建立單一日期與不同精度的 datetime64
    d_day = np.datetime64("2026-05-01")
    d_sec = np.datetime64("2026-05-01T09:30:00")
    print("=== 基本 datetime64 ===")
    print("日精度：", d_day, "| dtype:", d_day.dtype)
    print("秒精度：", d_sec, "| dtype:", d_sec.dtype)

    # 2. 使用 arange 建立日期範圍
    week = np.arange(np.datetime64("2026-05-01"), np.datetime64("2026-05-08"), dtype="datetime64[D]")
    print("\n=== 一週日期序列 ===")
    print(week)

    # 3. timedelta64 加減與單位換算
    deadline = d_day + np.timedelta64(14, "D")
    diff = np.datetime64("2026-12-31") - d_day
    diff_hours = diff.astype("timedelta64[h]")
    diff_weeks = diff / np.timedelta64(1, "W")

    print("\n=== timedelta64 運算 ===")
    print("14 天後期限：", deadline)
    print(f"距離年底相差：{diff}（約 {diff_hours}，或 {diff_weeks:.2f} 週）")

    # 4. 處理缺失時間 NaT 與批次時間差
    events = np.array(["2026-05-01", "NaT", "2026-05-10", "2026-05-20"], dtype="datetime64[D]")
    valid_events = events[~np.isnat(events)]
    intervals = np.diff(valid_events)

    print("\n=== NaT 過濾與事件間隔 ===")
    print("原始事件：", events)
    print("有效事件：", valid_events)
    print("相鄰間隔：", intervals)


if __name__ == "__main__":
    main()
