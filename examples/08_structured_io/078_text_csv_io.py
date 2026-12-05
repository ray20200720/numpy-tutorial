"""範例 078：文字檔與 CSV 讀寫 (savetxt, loadtxt, genfromtxt)

學習目標：
- 使用 `np.savetxt` 將 2D 陣列輸出為含表頭與指定格式的 CSV 檔。
- 使用 `np.loadtxt` 讀取乾淨的數值 CSV 檔並跳過表頭列。
- 使用 `np.genfromtxt` 處理含有缺失值 (`""` / `"N/A"`) 的 CSV 資料。

重點觀念：
- `savetxt` 的 `comments=""` 可避免表頭行首被自動加上 `# `。
- `loadtxt` 速度快但要求每欄皆為有效數值；遇缺失值應改用 `genfromtxt`。
- `genfromtxt` 可透過 `missing_values` 與 `filling_values` 彈性處理各種缺值標記。
"""

from pathlib import Path
import tempfile
import numpy as np


def main() -> None:
    data = np.array([[1.0, 22.5, 60.0], [2.0, 23.8, 58.5], [3.0, 21.2, 65.0]])

    with tempfile.TemporaryDirectory() as tmp_dir:
        clean_csv = Path(tmp_dir) / "sensor_clean.csv"
        dirty_csv = Path(tmp_dir) / "sensor_missing.csv"

        # 1. 使用 savetxt 寫出 CSV
        np.savetxt(
            clean_csv,
            data,
            delimiter=",",
            header="id,temp_c,humidity",
            comments="",
            fmt=["%d", "%.1f", "%.1f"],
        )
        print("=== savetxt 寫出的 CSV 內容 ===")
        print(clean_csv.read_text(encoding="utf-8").strip())

        # 2. 使用 loadtxt 讀取乾淨 CSV
        loaded = np.loadtxt(clean_csv, delimiter=",", skiprows=1)
        print("\n=== loadtxt 讀取結果 ===")
        print(loaded)
        print("與原始資料一致：", np.allclose(loaded, data))

        # 3. 使用 genfromtxt 處理含缺值的 CSV
        dirty_csv.write_text(
            "id,temp_c,humidity\n"
            "1,22.5,60.0\n"
            "2,,58.5\n"
            "3,21.2,N/A\n",
            encoding="utf-8",
        )
        parsed = np.genfromtxt(
            dirty_csv,
            delimiter=",",
            skip_header=1,
            missing_values=["", "N/A"],
            filling_values=np.nan,
        )
        print("\n=== genfromtxt 處理缺值結果 ===")
        print(parsed)
        print("忽略 NaN 計算各欄平均：", np.round(np.nanmean(parsed, axis=0), 2))


if __name__ == "__main__":
    main()
