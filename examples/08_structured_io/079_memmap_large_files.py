"""範例 079：記憶體映射 (np.memmap) 處理超大陣列檔案

學習目標：
- 使用 `np.memmap` 建立磁碟支援的陣列，以分塊方式寫入資料而不一次佔滿 RAM。
- 以唯讀模式 (`mode="r"`) 開啟映射檔，只將切片存取到的區塊載入記憶體。
- 了解 `flush()` 確保修改寫回磁碟的重要性。

重點觀念：
- `np.memmap` 透過作業系統虛擬記憶體將磁碟檔案映射為 `ndarray` 介面。
- 適合超過實體記憶體容量的科學資料集或特徵矩陣，且支援標準切片與廣播運算。
- 讀取 raw `memmap` 檔時必須記住原始 `dtype` 與 `shape`（亦可用 `np.lib.format.open_memmap` 存成 `.npy` 檔頭）。
"""

from pathlib import Path
import tempfile
import numpy as np


def main() -> None:
    shape = (2000, 500)  # 1,000,000 個 float32，約 3.81 MB（實務上可達數十 GB）
    dtype = np.float32
    chunk_rows = 500

    with tempfile.TemporaryDirectory() as tmp_dir:
        dat_path = Path(tmp_dir) / "large_matrix.dat"

        # 1. 建立新映射檔並分塊寫入，模擬不一次將整個陣列放進記憶體
        fp = np.memmap(dat_path, dtype=dtype, mode="w+", shape=shape)
        for start in range(0, shape[0], chunk_rows):
            end = start + chunk_rows
            fp[start:end] = np.arange(start, end, dtype=dtype)[:, None] * 0.1
        fp.flush()
        del fp  # 關閉映射物件

        size_mb = dat_path.stat().st_size / (1024 * 1024)
        print("=== 建立 memmap 檔案 ===")
        print(f"形狀：{shape}, 型別：{dtype}, 檔案大小：{size_mb:.2f} MB")

        # 2. 以唯讀模式開啟，只讀取部分切片進行統計
        ro = np.memmap(dat_path, dtype=dtype, mode="r", shape=shape)
        print("\n=== 唯讀模式切片存取 ===")
        print("第 0 列前 5 筆   ：", ro[0, :5])
        print("第 1500 列前 5 筆：", np.round(ro[1500, :5], 2))

        # 3. 分塊計算整體平均值（記憶體占用極低）
        total = 0.0
        for start in range(0, shape[0], chunk_rows):
            total += float(np.sum(ro[start : start + chunk_rows], dtype=np.float64))
        mean_val = total / ro.size
        print(f"分塊計算整體平均：{mean_val:.2f}")
        del ro


if __name__ == "__main__":
    main()
