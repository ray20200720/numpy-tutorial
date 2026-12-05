"""範例 075：工作日計算 (busday_count, is_busday, busday_offset)

學習目標：
- 使用 `np.is_busday` 判斷日期是否為工作日（預設週一至週五）。
- 使用 `np.busday_count` 計算兩個日期之間的工作天數，並納入自訂國定假日。
- 使用 `np.busday_offset` 計算 N 個工作日後的日期，處理遇假日順延 (`roll`)。

重點觀念：
- `np.busdaycalendar` 可自訂每週工作天 `weekmask` 與假日清單 `holidays`，重複使用更簡潔。
- `busday_count(beg, end)` 採半開區間 `[beg, end)`，不含結束日當天。
- 當起始日不是工作日，呼叫 `busday_offset` 需設定 `roll="forward"` 或 `"backward"`，否則會報錯。
"""

import numpy as np


def main() -> None:
    # 1. 建立 2026 年 5 月的日期區間（含勞動節範例假日）
    may_days = np.arange("2026-05-01", "2026-05-11", dtype="datetime64[D]")
    holidays = ["2026-05-01"]  # 假設 5/1 為國定假日
    cal = np.busdaycalendar(weekmask="Mon Tue Wed Thu Fri", holidays=holidays)

    is_work = np.is_busday(may_days, busdaycal=cal)
    print("=== 2026/05/01 ~ 05/10 工作日檢查（5/1 為假日）===")
    for day, flag in zip(may_days, is_work):
        print(f"  {day} -> {'工作日' if flag else '假日'}")

    # 2. 計算區間內工作天數（半開區間 [start, end)）
    start = np.datetime64("2026-05-01")
    end = np.datetime64("2026-06-01")
    workdays_default = np.busday_count(start, end)
    workdays_with_hol = np.busday_count(start, end, busdaycal=cal)
    print("\n=== 2026 年 5 月工作天數 ===")
    print(f"不含國定假日：{workdays_default} 天")
    print(f"扣除 5/1 假日：{workdays_with_hol} 天")

    # 3. 計算交期：從 5/1（假日）順延至下一個工作日，再加 5 個工作日
    delivery = np.busday_offset(start, 5, roll="forward", busdaycal=cal)
    prev_workday = np.busday_offset(np.datetime64("2026-05-03"), 0, roll="backward", busdaycal=cal)
    print("\n=== 工作日偏移 busday_offset ===")
    print(f"從 {start} 順延並加 5 個工作日：{delivery}")
    print(f"2026-05-03（週日）往前找最近工作日：{prev_workday}")


if __name__ == "__main__":
    main()
