# NumPy Tutorial — 100 個由淺入深的學習範例

這是一個使用 [`uv`](https://docs.astral.sh/uv/) 管理的 NumPy 互動學習專案，包含 **10 個章節、共 100 個獨立可執行的 Python 範例**，全面採用 **NumPy 2.x 現代語法**（例如 `np.random.default_rng()`、`np.strings`、`np.polynomial.Polynomial`、`sliding_window_view` 等）。

## 快速開始

### 1. 安裝環境

請先確認已安裝 [`uv`](https://docs.astral.sh/uv/getting-started/installation/)，接著執行：

```bash
uv sync
```

### 2. 執行範例

執行單一範例：

```bash
uv run python examples/01_basics/001_hello_numpy.py
```

使用內建的 `run_all.py` 工具執行全部、特定章節或單一編號範例：

```bash
# 執行全部 100 個範例並驗證結果
uv run python run_all.py

# 只執行特定章節（例如第 07 章線性代數）
uv run python run_all.py --chapter 07

# 執行指定編號的範例並顯示完整輸出（例如第 98 題神經網路）
uv run python run_all.py --number 98

# 嚴格模式（將所有警告視為錯誤）
uv run python run_all.py --strict
```

---

## 課程目錄（100 個範例）

### 第 01 章：陣列基礎與建立 (`examples/01_basics/`)
| 編號 | 檔案 | 主題說明 |
| :--- | :--- | :--- |
| 001 | [`001_hello_numpy.py`](examples/01_basics/001_hello_numpy.py) | 認識 NumPy 與建立第一個 `ndarray` |
| 002 | [`002_array_attributes.py`](examples/01_basics/002_array_attributes.py) | 陣列屬性：`shape`, `ndim`, `size`, `dtype`, `itemsize`, `nbytes` |
| 003 | [`003_zeros_ones_full.py`](examples/01_basics/003_zeros_ones_full.py) | 使用 `zeros`, `ones`, `full`, `empty` 建立陣列 |
| 004 | [`004_arange_linspace.py`](examples/01_basics/004_arange_linspace.py) | 使用 `arange` 與 `linspace` 建立等差數列 |
| 005 | [`005_logspace_geomspace.py`](examples/01_basics/005_logspace_geomspace.py) | 使用 `logspace` 與 `geomspace` 建立對數與等比數列 |
| 006 | [`006_identity_eye_diag.py`](examples/01_basics/006_identity_eye_diag.py) | 單位矩陣與對角矩陣：`eye`, `identity`, `diag`, `tri` |
| 007 | [`007_like_functions.py`](examples/01_basics/007_like_functions.py) | 建立同形狀陣列：`zeros_like`, `ones_like`, `full_like`, `empty_like` |
| 008 | [`008_dtypes_and_casting.py`](examples/01_basics/008_dtypes_and_casting.py) | 資料型別 (`dtype`)、轉型 (`astype`) 與整數溢位觀念 |
| 009 | [`009_python_list_vs_numpy.py`](examples/01_basics/009_python_list_vs_numpy.py) | Python List 與 NumPy 陣列的效能與記憶體比較 |
| 010 | [`010_copy_vs_view.py`](examples/01_basics/010_copy_vs_view.py) | 淺拷貝 (View) 與深拷貝 (Copy) 及 `np.shares_memory` |

### 第 02 章：索引、切片與篩選 (`examples/02_indexing/`)
| 編號 | 檔案 | 主題說明 |
| :--- | :--- | :--- |
| 011 | [`011_1d_indexing_slicing.py`](examples/02_indexing/011_1d_indexing_slicing.py) | 一維陣列的索引、負索引與切片 |
| 012 | [`012_2d_indexing_slicing.py`](examples/02_indexing/012_2d_indexing_slicing.py) | 二維陣列的列/欄索引與子矩陣切片 |
| 013 | [`013_3d_and_ellipsis.py`](examples/02_indexing/013_3d_and_ellipsis.py) | 三維陣列索引與省略號 (`...`) 用法 |
| 014 | [`014_boolean_indexing.py`](examples/02_indexing/014_boolean_indexing.py) | 布林遮罩 (Boolean Indexing) 條件篩選 |
| 015 | [`015_compound_boolean_masks.py`](examples/02_indexing/015_compound_boolean_masks.py) | 複合條件篩選 (`&`, `\|`, `~`) 與括號重要性 |
| 016 | [`016_fancy_indexing.py`](examples/02_indexing/016_fancy_indexing.py) | 花式索引 (Fancy Indexing) 與整數陣列索引 |
| 017 | [`017_np_where.py`](examples/02_indexing/017_np_where.py) | 使用 `np.where` 進行條件選取、替換與查詢索引 |
| 018 | [`018_np_select_choose.py`](examples/02_indexing/018_np_select_choose.py) | 多重條件分支：`np.select` 與 `np.piecewise` |
| 019 | [`019_nonzero_argwhere.py`](examples/02_indexing/019_nonzero_argwhere.py) | 尋找非零元素與座標：`nonzero`, `argwhere`, `flatnonzero` |
| 020 | [`020_take_put_clip.py`](examples/02_indexing/020_take_put_clip.py) | 進階取值、寫入與數值截斷：`take`, `put`, `clip` |

### 第 03 章：形狀操作與陣列重組 (`examples/03_reshaping/`)
| 編號 | 檔案 | 主題說明 |
| :--- | :--- | :--- |
| 021 | [`021_reshape_and_minus_one.py`](examples/03_reshaping/021_reshape_and_minus_one.py) | 使用 `reshape` 與自動推算維度 `-1` |
| 022 | [`022_flatten_vs_ravel.py`](examples/03_reshaping/022_flatten_vs_ravel.py) | 展平陣列：`flatten` (拷貝) 與 `ravel` (視圖) 的差異 |
| 023 | [`023_transpose_swapaxes.py`](examples/03_reshaping/023_transpose_swapaxes.py) | 轉置 (`.T`, `transpose`, `moveaxis`) 與軸交換 (`swapaxes`) |
| 024 | [`024_newaxis_expand_squeeze.py`](examples/03_reshaping/024_newaxis_expand_squeeze.py) | 增減維度：`np.newaxis`, `expand_dims`, `squeeze` |
| 025 | [`025_concatenate_stack.py`](examples/03_reshaping/025_concatenate_stack.py) | 陣列串接 (`concatenate`) 與堆疊 (`stack`) 的差異 |
| 026 | [`026_vstack_hstack_dstack.py`](examples/03_reshaping/026_vstack_hstack_dstack.py) | 垂直、水平與深度堆疊：`vstack`, `hstack`, `dstack`, `column_stack` |
| 027 | [`027_split_array.py`](examples/03_reshaping/027_split_array.py) | 分割陣列：`split`, `array_split`, `hsplit`, `vsplit` |
| 028 | [`028_tile_and_repeat.py`](examples/03_reshaping/028_tile_and_repeat.py) | 重複陣列元素：`tile` 與 `repeat` 比較 |
| 029 | [`029_roll_flip_rot90.py`](examples/03_reshaping/029_roll_flip_rot90.py) | 陣列翻轉、旋轉與循環位移：`flip`, `rot90`, `roll` |
| 030 | [`030_pad_arrays.py`](examples/03_reshaping/030_pad_arrays.py) | 陣列邊界填充：`np.pad` 的多種填充模式 |

### 第 04 章：向量化運算與廣播機制 (`examples/04_broadcasting/`)
| 編號 | 檔案 | 主題說明 |
| :--- | :--- | :--- |
| 031 | [`031_elementwise_arithmetic.py`](examples/04_broadcasting/031_elementwise_arithmetic.py) | 逐元素四則運算、整數除法、餘數與次方 |
| 032 | [`032_ufuncs_math.py`](examples/04_broadcasting/032_ufuncs_math.py) | 通用函式 (ufuncs)：三角、指數、對數與平方根 |
| 033 | [`033_rounding_and_mod.py`](examples/04_broadcasting/033_rounding_and_mod.py) | 四捨五入、取整與餘數：`round`, `floor`, `ceil`, `trunc`, `divmod` |
| 034 | [`034_broadcasting_basics.py`](examples/04_broadcasting/034_broadcasting_basics.py) | 廣播機制 (Broadcasting) 基礎規則與相容性 |
| 035 | [`035_broadcasting_2d_1d.py`](examples/04_broadcasting/035_broadcasting_2d_1d.py) | 二維與一維廣播實戰：Z-score 標準化與 Min-Max 正規化 |
| 036 | [`036_broadcasting_outer_grid.py`](examples/04_broadcasting/036_broadcasting_outer_grid.py) | 利用廣播建立九九乘法表與兩點距離矩陣 |
| 037 | [`037_ufunc_reduce_accumulate.py`](examples/04_broadcasting/037_ufunc_reduce_accumulate.py) | ufunc 進階方法：`reduce`, `accumulate`, `reduceat`, `outer` |
| 038 | [`038_ufunc_at_in_place.py`](examples/04_broadcasting/038_ufunc_at_in_place.py) | 無緩衝原地操作 `np.add.at`（解決重複索引累加問題） |
| 039 | [`039_bitwise_operations.py`](examples/04_broadcasting/039_bitwise_operations.py) | 位元運算：`bitwise_and`, `bitwise_or`, `bitwise_xor`, 位移 |
| 040 | [`040_floating_point_comparison.py`](examples/04_broadcasting/040_floating_point_comparison.py) | 浮點數精度與近似比較：`isclose`, `allclose`, `isnan`, `isinf` |

### 第 05 章：聚合、統計與排序 (`examples/05_statistics/`)
| 編號 | 檔案 | 主題說明 |
| :--- | :--- | :--- |
| 041 | [`041_basic_aggregations.py`](examples/05_statistics/041_basic_aggregations.py) | 基本聚合運算 (`sum`, `prod`, `min`, `max`) 與 `axis`, `keepdims` |
| 042 | [`042_mean_median_std_var.py`](examples/05_statistics/042_mean_median_std_var.py) | 集中趨勢與離散程度：`mean`, `median`, `std`, `var`, `average` |
| 043 | [`043_percentiles_quantiles.py`](examples/05_statistics/043_percentiles_quantiles.py) | 百分位數、四分位數與全距：`percentile`, `quantile`, `np.ptp` |
| 044 | [`044_cumsum_cumprod_diff.py`](examples/05_statistics/044_cumsum_cumprod_diff.py) | 累積和、累積積、差分與數值梯度：`cumsum`, `diff`, `gradient` |
| 045 | [`045_argmin_argmax.py`](examples/05_statistics/045_argmin_argmax.py) | 尋找極值索引：`argmin`, `argmax`, `unravel_index` |
| 046 | [`046_handling_nan_stats.py`](examples/05_statistics/046_handling_nan_stats.py) | 處理缺失值 NaN 的統計函式：`nansum`, `nanmean`, `nanstd` |
| 047 | [`047_sort_and_argsort.py`](examples/05_statistics/047_sort_and_argsort.py) | 排序與間接排序：`sort`, `argsort` 與降冪排序 |
| 048 | [`048_lexsort_and_partition.py`](examples/05_statistics/048_lexsort_and_partition.py) | 多鍵排序 (`lexsort`) 與部分排序 (`partition` 找 Top-K) |
| 049 | [`049_unique_and_set_ops.py`](examples/05_statistics/049_unique_and_set_ops.py) | 唯一值計數與集合運算：`unique`, `isin`, `intersect1d`, `setdiff1d` |
| 050 | [`050_histogram_and_bincount.py`](examples/05_statistics/050_histogram_and_bincount.py) | 直方圖、分箱與相關係數：`histogram`, `bincount`, `digitize`, `corrcoef` |

### 第 06 章：亂數生成與機率分布 (`examples/06_random/`)
| 編號 | 檔案 | 主題說明 |
| :--- | :--- | :--- |
| 051 | [`051_modern_rng_basics.py`](examples/06_random/051_modern_rng_basics.py) | 現代亂數生成器 `np.random.default_rng` 與種子重現性 |
| 052 | [`052_uniform_and_integers.py`](examples/06_random/052_uniform_and_integers.py) | 均勻分布與隨機整數：`random`, `uniform`, `integers` |
| 053 | [`053_normal_distribution.py`](examples/06_random/053_normal_distribution.py) | 常態分布與驗證 68-95-99.7 經驗法則 |
| 054 | [`054_choice_and_sampling.py`](examples/06_random/054_choice_and_sampling.py) | 隨機抽樣與加權抽樣 (`choice`) |
| 055 | [`055_shuffle_and_permutation.py`](examples/06_random/055_shuffle_and_permutation.py) | 洗牌、隨機排列與資料集 Train/Test 切分 |
| 056 | [`056_discrete_distributions.py`](examples/06_random/056_discrete_distributions.py) | 離散機率分布：二項、卜瓦松、幾何分布 |
| 057 | [`057_continuous_distributions.py`](examples/06_random/057_continuous_distributions.py) | 連續機率分布：指數、Gamma、Beta、卡方分布 |
| 058 | [`058_multivariate_normal.py`](examples/06_random/058_multivariate_normal.py) | 多變量常態分布 (`multivariate_normal`) 與共變異數驗證 |
| 059 | [`059_monte_carlo_pi.py`](examples/06_random/059_monte_carlo_pi.py) | 蒙地卡羅模擬：向量化估算圓周率 π |
| 060 | [`060_random_walk_simulation.py`](examples/06_random/060_random_walk_simulation.py) | 隨機漫步 (Random Walk) 多路徑向量化模擬 |

### 第 07 章：線性代數與矩陣運算 (`examples/07_linalg/`)
| 編號 | 檔案 | 主題說明 |
| :--- | :--- | :--- |
| 061 | [`061_dot_matmul_at.py`](examples/07_linalg/061_dot_matmul_at.py) | 內積與矩陣乘法：`dot`, `matmul`, `@`, `inner`, `outer`, `vecdot` |
| 062 | [`062_matrix_transpose_trace_det.py`](examples/07_linalg/062_matrix_transpose_trace_det.py) | 矩陣跡、行列式、秩與矩陣次方 |
| 063 | [`063_matrix_inverse_pinv.py`](examples/07_linalg/063_matrix_inverse_pinv.py) | 反矩陣 (`inv`) 與偽反矩陣 (`pinv`) |
| 064 | [`064_solve_linear_systems.py`](examples/07_linalg/064_solve_linear_systems.py) | 解線性聯立方程組：`linalg.solve` vs `inv` 比較 |
| 065 | [`065_least_squares_regression.py`](examples/07_linalg/065_least_squares_regression.py) | 最小平方法與線性迴歸 (`linalg.lstsq`) |
| 066 | [`066_norms_and_distances.py`](examples/07_linalg/066_norms_and_distances.py) | 向量與矩陣範數 (`linalg.norm`) 與餘弦相似度 |
| 067 | [`067_eigenvalues_eigenvectors.py`](examples/07_linalg/067_eigenvalues_eigenvectors.py) | 特徵值與特徵向量：`linalg.eig` 與對稱矩陣 `linalg.eigh` |
| 068 | [`068_svd_decomposition.py`](examples/07_linalg/068_svd_decomposition.py) | 奇異值分解 (SVD) 與低秩近似壓縮 |
| 069 | [`069_qr_cholesky_decomposition.py`](examples/07_linalg/069_qr_cholesky_decomposition.py) | QR 分解與 Cholesky 分解 |
| 070 | [`070_einsum_basics_and_advanced.py`](examples/07_linalg/070_einsum_basics_and_advanced.py) | 愛因斯坦求和約定 (`np.einsum`) 完整指南 |

### 第 08 章：結構化陣列、字串、時間與檔案 I/O (`examples/08_structured_io/`)
| 編號 | 檔案 | 主題說明 |
| :--- | :--- | :--- |
| 071 | [`071_structured_arrays.py`](examples/08_structured_io/071_structured_arrays.py) | 結構化陣列 (Structured Arrays) 建立、查詢與排序 |
| 072 | [`072_masked_arrays.py`](examples/08_structured_io/072_masked_arrays.py) | 遮罩陣列 (`np.ma`) 處理無效或缺失資料 |
| 073 | [`073_string_operations.py`](examples/08_structured_io/073_string_operations.py) | 向量化字串處理 (`np.strings`) |
| 074 | [`074_datetime64_basics.py`](examples/08_structured_io/074_datetime64_basics.py) | 日期時間型別 `datetime64` 與 `timedelta64` |
| 075 | [`075_business_days_and_ranges.py`](examples/08_structured_io/075_business_days_and_ranges.py) | 工作日計算：`busday_count`, `is_busday`, `busday_offset` |
| 076 | [`076_save_load_npy.py`](examples/08_structured_io/076_save_load_npy.py) | 二進位格式儲存與讀取：`np.save`, `np.load` |
| 077 | [`077_savez_compressed.py`](examples/08_structured_io/077_savez_compressed.py) | 多陣列打包與壓縮：`np.savez`, `np.savez_compressed` |
| 078 | [`078_text_csv_io.py`](examples/08_structured_io/078_text_csv_io.py) | 文字檔與 CSV 讀寫：`savetxt`, `loadtxt`, `genfromtxt` |
| 079 | [`079_memmap_large_files.py`](examples/08_structured_io/079_memmap_large_files.py) | 記憶體映射 (`np.memmap`) 處理超大陣列檔案 |
| 080 | [`080_polynomial_fitting.py`](examples/08_structured_io/080_polynomial_fitting.py) | 多項式擬合、求值、微分與求根 (`np.polynomial.Polynomial`) |

### 第 09 章：進階效能優化與底層原理 (`examples/09_performance/`)
| 編號 | 檔案 | 主題說明 |
| :--- | :--- | :--- |
| 081 | [`081_memory_layout_c_vs_f.py`](examples/09_performance/081_memory_layout_c_vs_f.py) | 記憶體佈局：C-order 與 F-order 對存取效能的影響 |
| 082 | [`082_strides_explained.py`](examples/09_performance/082_strides_explained.py) | 深入理解 `strides` (步長) 與零拷貝視圖原理 |
| 083 | [`083_sliding_window_view.py`](examples/09_performance/083_sliding_window_view.py) | 滑動視窗 (`sliding_window_view`) 實現移動平均與 2D 視窗 |
| 084 | [`084_inplace_operations_memory.py`](examples/09_performance/084_inplace_operations_memory.py) | 原地運算 (`+=`, `out=`) 減少暫存記憶體配置 |
| 085 | [`085_vectorize_vs_true_vectorization.py`](examples/09_performance/085_vectorize_vs_true_vectorization.py) | 破除迷思：`np.vectorize` vs 真正的向量化 |
| 086 | [`086_meshgrid_and_mgrid.py`](examples/09_performance/086_meshgrid_and_mgrid.py) | 網格座標生成：`meshgrid`, `mgrid`, `ogrid`, `sparse=True` |
| 087 | [`087_broadcast_to_and_shapes.py`](examples/09_performance/087_broadcast_to_and_shapes.py) | 零拷貝廣播視圖：`broadcast_to`, `broadcast_arrays`, `broadcast_shapes` |
| 088 | [`088_ufunc_custom_frompyfunc.py`](examples/09_performance/088_ufunc_custom_frompyfunc.py) | 進階技巧：`apply_along_axis` 與 `frompyfunc` |
| 089 | [`089_batch_matrix_operations.py`](examples/09_performance/089_batch_matrix_operations.py) | 批次矩陣運算（3D/4D 張量與 `@` / `einsum`） |
| 090 | [`090_benchmarking_best_practices.py`](examples/09_performance/090_benchmarking_best_practices.py) | NumPy 效能基準測試與常見陷阱 |

### 第 10 章：實戰應用專題 (`examples/10_applications/`)
| 編號 | 檔案 | 主題說明 |
| :--- | :--- | :--- |
| 091 | [`091_image_processing_basics.py`](examples/10_applications/091_image_processing_basics.py) | 影像處理基礎：灰階轉換、裁切、亮度/對比調整與翻轉 |
| 092 | [`092_2d_convolution_blur_edge.py`](examples/10_applications/092_2d_convolution_blur_edge.py) | 手寫 2D 捲積濾波器：均值模糊與 Sobel 邊緣偵測 |
| 093 | [`093_fft_signal_filtering.py`](examples/10_applications/093_fft_signal_filtering.py) | 快速傅立葉轉換 (`np.fft`) 進行頻譜分析與訊號去噪 |
| 094 | [`094_pca_from_scratch.py`](examples/10_applications/094_pca_from_scratch.py) | 用純 NumPy 從零實作主成分分析 (PCA) |
| 095 | [`095_kmeans_clustering.py`](examples/10_applications/095_kmeans_clustering.py) | 用純 NumPy 向量化實作 K-Means 分群演算法 |
| 096 | [`096_knn_classifier.py`](examples/10_applications/096_knn_classifier.py) | 用純 NumPy 廣播距離矩陣實作 KNN 分類器 |
| 097 | [`097_linear_regression_gd.py`](examples/10_applications/097_linear_regression_gd.py) | 用純 NumPy 實作梯度下降法線性迴歸 |
| 098 | [`098_neural_network_mlp.py`](examples/10_applications/098_neural_network_mlp.py) | 用純 NumPy 實作兩層神經網路 (MLP) 解決 XOR 問題 |
| 099 | [`099_portfolio_optimization.py`](examples/10_applications/099_portfolio_optimization.py) | 金融應用：蒙地卡羅投資組合最佳化與夏普比率 |
| 100 | [`100_game_of_life.py`](examples/10_applications/100_game_of_life.py) | 康威生命遊戲 (Conway's Game of Life) 向量化實作 |
