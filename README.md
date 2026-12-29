# 期末專題：不用 Q-learning，動態規劃能做到多好？

氫燃料電池車有兩個電源（燃料電池和電池），每一秒要決定各出多少電。我們用論文的六條行駛循環，只以課堂教的動態規劃來解，再和論文的 IQL（隱式 Q-learning）比較。

- **模型一：Deterministic DP**，事先知道整段路程，當作標竿。
- **模型二：Stochastic DP**（課堂的 MDP＋值迭代），不知道未來，每秒做決策。

研究的論文：Chen et al., "Dynamic Programming-Guided Implicit Q-Learning for Energy Management of Fuel Cell Hybrid Electric Vehicles," *Energies* 2026, 19, 6101（CC BY 4.0），https://doi.org/10.3390/en19246101

## 下載

在 GitHub 頁面按綠色的 **Code → Download ZIP**，解壓縮即可。會用 git 的話，也可以用 `git clone`。

## 執行

需要 Python 3.10 以上。在專案資料夾打開終端機：

```bash
pip install -r code/requirements.txt
cd code
python toy_example.py     # 手算小例子，幾秒鐘
python run_mdp.py         # 主要結果：兩個模型跑六條循環，約 1.5 分鐘
python plot_mdp.py        # 畫圖，存到 figures/
```

（Mac 或 Linux 請把 `python` 換成 `python3`。）

結果檔已經附在裡面，只想看結果的話不用執行：看 `notes/mdp_results.md` 和 `figures/`。

## 資料夾

| 位置 | 內容 |
|---|---|
| `code/` | 所有程式 |
| `data/` | 六條行駛循環的資料，欄位與單位見 `data/README.md` |
| `figures/` | 結果圖；`deck_*.png` 是投影片用的版本 |
| `notes/` | 結果說明：`mdp_results.md`（主要）、`dp_results.md`（確定性 DP）、`toy_example.md`（手算例子） |

## 程式

| 檔案 | 用途 |
|---|---|
| `fchev_model.py` | 車輛模型：功率需求、燃料電池、電池 |
| `dp_solver.py` | 模型一：反向遞迴＋前向模擬 |
| `mdp_solver.py` | 模型二：數轉移次數＋值迭代 |
| `baselines.py` | 對照用的簡單規則 |
| `paper_data.py` | 讀取六條行駛循環 |
| `run_mdp.py`、`plot_mdp.py` | 主要結果與圖 |
| `run_all.py` | 確定性 DP 的完整結果與圖（約 30 秒） |
| `verify_dp.py`、`verify_mdp.py` | 獨立驗證 |
| `check_digitisation_effect.py`、`write_mdp_notes.py` | 還原誤差的影響、產生 `mdp_results.md` |
| `digitise_cycles.py`、`calibrate_demand.py`、`extract_paper_figures.py` | 從論文 PDF 還原資料，**一般不用執行**；要執行時，先從上面的 DOI 下載論文，存成專案資料夾裡的 `energies-19-06101.pdf` |

## 主要結果

| 比各自的 Deterministic DP 多用的等效氫耗 | Cycle I (US06) | Cycle II（實際道路） |
|---|---|---|
| 我們：Stochastic DP（無 Q-learning） | +6.72% | +7.53% |
| 我們：手調規則 | +5.33% | +4.69% |
| 論文：IQL | +3.72% | +2.32% |

## 要注意的地方

- 我們只能近似重現論文：US06 的等效氫耗，我們是 242.5 g，論文是 215.408 g（高 12.6%）。論文沒有公布元件曲線的數值，所以曲線是從論文的圖讀出來的，需求功率模型則用論文 Fig. 9a 校正。
- 和論文比較時請比百分比，不要直接比公克數。
- Cycle II 是由 Fig. 8b 還原的近似資料；原始 GPS 檔需向作者索取。
- 程式和結果檔裡寫的 DP 就是 Deterministic DP，MDP 就是 Stochastic DP。
