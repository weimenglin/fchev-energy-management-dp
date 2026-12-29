# 資料集說明

論文用六條行駛循環：四條訓練、兩條測試。

| 循環 | 用途 | 檔案 | 來源 |
|---|---|---|---|
| ARTEMIS Urban | 訓練 | `artemis_urban_digitised.csv` | 由論文 Fig. 6 還原 |
| FTP-75 | 訓練 | `ftpcol.txt`（程式從第 16 秒開始用，和 Fig. 6 一致） | 美國環保署 (EPA) |
| CCBC | 訓練 | `ccbc_digitised.csv` | 由論文 Fig. 6 還原 |
| HWFET | 訓練 | `hwycol.txt` | EPA |
| Cycle I (US06) | 測試 | `us06col.txt` | EPA |
| Cycle II（實際道路） | 測試 | `cycle2_digitised.csv` | 由論文 Fig. 8b 還原，**近似值** |

另外，`uddscol.txt`（UDDS，EPA）只用在確定性 DP 的補充測試；`digitisation_check.json` 是還原誤差的檢查結果（還原 US06 的車速 RMSE 約 0.13 m/s）。

## 欄位

- `*_digitised.csv`：第 1 欄時間（秒），第 2 欄車速（**公尺／秒**），逗號分隔，第 1 行是註解。
- `*.txt`（EPA）：第 1 欄時間（秒），第 2 欄車速（**英里／小時**），Tab 分隔，前 2 行是標題。程式會自動換算成公尺／秒。

兩種檔案單位不同，自己讀檔時要注意。最簡單的方法是用 `code/paper_data.py`：

```python
from paper_data import speed, cycle
v = speed("Cycle II")      # 車速 (m/s)，每秒一點
c = cycle("Cycle II")      # c["pd"] 是每秒的需求功率 (kW)
```

## 引用

還原的資料取自 Chen et al., *Energies* 2026, 19, 6101（CC BY 4.0），https://doi.org/10.3390/en19246101 。原始 GPS 檔需向論文作者索取。
