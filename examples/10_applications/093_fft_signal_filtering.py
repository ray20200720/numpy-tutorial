"""範例 093：快速傅立葉轉換 (`np.fft.rfft`, `rfftfreq`, `irfft`) 進行合成訊號頻譜分析與去噪

學習目標：
- 學會使用 `np.fft.rfft` 與 `np.fft.rfftfreq` 對實數時間序列進行頻譜分析。
- 學會計算單邊振幅頻譜，從含雜訊的混合訊號中找出主要頻率成分。
- 透過頻域濾波（低通濾波 / 門檻遮罩）搭配 `np.fft.irfft` 還原乾淨訊號，並量化去噪後的均方根誤差（RMSE）。

重點觀念：
- 對於實數訊號，傅立葉頻譜具有共軛對稱性，因此 `rfft` 只需計算非負頻率部分（長度為 `N//2 + 1`），比 `fft` 更快且更省記憶體。
- 頻率解析度為 `fs / N`，最大可表示頻率為奈奎斯特頻率 `fs / 2`。
- 在頻域將雜訊頻率歸零後再做逆轉換 `irfft(..., n=N)`，即可有效濾除高頻雜訊。
"""

import numpy as np


def main() -> None:
    print("=== 快速傅立葉轉換 (FFT) 頻譜分析與去噪 ===")
    rng = np.random.default_rng(42)

    # 1. 建立合成訊號：取樣率 1000 Hz，長度 1 秒
    fs = 1000.0
    n = 1000
    t = np.arange(n) / fs

    # 真實訊號由 50 Hz（振幅 2.0）與 120 Hz（振幅 1.0）組成
    clean = 2.0 * np.sin(2.0 * np.pi * 50.0 * t) + 1.0 * np.sin(2.0 * np.pi * 120.0 * t)
    noise = rng.normal(0.0, 1.2, size=n)
    noisy = clean + noise

    # 2. 執行實數 FFT 並計算單邊振幅譜
    spectrum = np.fft.rfft(noisy)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amplitudes = (2.0 / n) * np.abs(spectrum)
    amplitudes[0] /= 2.0  # 直流分量不需乘 2

    # 找出振幅最強的前 3 個頻率
    top_idx = np.argsort(amplitudes)[::-1][:3]
    print("偵測到的前 3 強頻率成分:")
    for idx in top_idx:
        print(f"  頻率 = {freqs[idx]:6.1f} Hz | 估計振幅 = {amplitudes[idx]:.3f}")

    # 3. 頻域去噪：保留振幅大於門檻的頻率成分（過濾寬頻白雜訊）
    threshold = 0.4
    mask = amplitudes >= threshold
    filtered_spectrum = np.where(mask, spectrum, 0.0)
    denoised = np.fft.irfft(filtered_spectrum, n=n)

    # 4. 評估去噪效果（RMSE 與訊噪比改善）
    rmse_before = np.sqrt(np.mean((noisy - clean) ** 2))
    rmse_after = np.sqrt(np.mean((denoised - clean) ** 2))
    corr_before = np.corrcoef(noisy, clean)[0, 1]
    corr_after = np.corrcoef(denoised, clean)[0, 1]

    print(f"\n保留頻率個數: {mask.sum()} / {len(freqs)}")
    print(f"去噪前 RMSE: {rmse_before:.4f} | 與真實訊號相關係數: {corr_before:.4f}")
    print(f"去噪後 RMSE: {rmse_after:.4f} | 與真實訊號相關係數: {corr_after:.4f}")
    print(f"誤差降低幅度: {(1.0 - rmse_after / rmse_before) * 100:.1f}%")


if __name__ == "__main__":
    main()
