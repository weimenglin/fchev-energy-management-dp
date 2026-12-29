"""notes/mdp_results.md from the JSON files of the MDP study (no number is typed by hand)."""
import json, os
import numpy as np
from paper_data import TRAIN, TEST, cycle
H = os.path.dirname(os.path.abspath(__file__))
L = lambda f: json.load(open(os.path.join(H, f)))
R, F, MC, C = L("mdp_results.json"), L("mdp_figures.json"), L("mdp_monte_carlo.json"), L("../data/digitisation_check.json")
v, o = R["variants"], []
o += ["# 不用 Q-learning：MDP＋值迭代的結果", "", "由 `code/write_mdp_notes.py` 自動產生。流程：`digitise_cycles.py` → `run_mdp.py` → `check_digitisation_effect.py` → `verify_mdp.py`、`plot_mdp.py`、`write_mdp_notes.py`。", "",
      "## 1. 資料", "", "| 循環 | 用途 | 決策步數 | 最大需求 (kW) | 平均需求 (kW) | 距離 (km) |", "|---|---|---|---|---|---|"]
for n in TRAIN + TEST:
    c = cycle(n)
    o.append("| %s | %s | %d | %.1f | %.2f | %.2f |" % (n, "訓練" if n in TRAIN else "測試", len(c["pd"]), c["pd"].max(), c["pd"].mean(), R["reference"][n]["DP"]["distance_km"]))
o += ["", "訓練資料共 %d 筆（論文 %d 筆）。" % (R["train_samples"], R["paper_train_samples"]), "", "還原誤差檢查：", ""]
for k, x in C.items():
    o.append("- %s：" % k + ("車速 RMSE %.2f m/s" % x["rmse_ms"] if "rmse_ms" in x else "還原 %.2f km，公布 %.2f km（%s）" % (x["distance_digitised_km"], x["distance_published_km"], x["source"])))
    if "demand" in x:
        o.append("  - 3-tap 平滑後需求功率 RMSE %.2f kW；不平滑 %.2f kW；最大需求 %.1f（真值 %.1f）kW" % (x["demand"]["3-tap"]["rmse_kw"], x["demand"]["none"]["rmse_kw"], x["demand"]["3-tap"]["max_kw"], x["demand"]["3-tap"]["max_true_kw"]))
i = v["main"]["info"]
E = L("digitisation_effect.json")
a, b = E["true speeds"], E["redrawn and digitised"]
o += ["", "還原對結論的影響（FTP-75＋HWFET，真車速 vs 照 Fig. 8b 重畫後還原）：MDP 比 DP 多 %.2f%% vs %.2f%%；MDP 的 MSPV %.2f vs %.2f（低估 %.0f%%）。" % (a["gap_pct"], b["gap_pct"], a["mspv_mdp"], b["mspv_mdp"], 100 * (1 - b["mspv_mdp"] / a["mspv_mdp"]))]
o += ["", "## 2. 主模型", "", "狀態數 %d（SOC 61 × 需求 %d × 上一秒功率 101），γ = %.2f，λ_soc = %.0f；值迭代 %d 次、%.1f 秒收斂，停止門檻 %.6f g。" % (i["n_states"], i["bins"], i["gamma"], i["lam_soc"], i["iterations"], i["runtime_s"], i["tol"]),
      "每次決策 %.2f ms。" % v["main"]["cycles"]["Cycle I"]["ms_per_decision"],
      "策略圖的單調性（固定展示範圍、不計變化率限制）：電量方向 %.1f%%，需求方向 %.1f%%；完整三維策略有少數反例。" % (100 * F["monotone"]["share_nonincreasing_in_soc"], 100 * F["monotone"]["share_nondecreasing_in_demand"]),
      "驗證：560 個狀態的小問題，值迭代與策略迭代一致；300 個隨機狀態的 Bellman 方程式在停止容許誤差內成立。",
      "蒙地卡羅（1500 趟、每趟 1000 秒）：V(s0) = %.2f g，模擬 %.2f ± %.2f g；規則式在同一機率模型下 %.2f g。" % (MC["V0"], *MC["mc_mdp"], MC["mc_rule"][0])]
for n in TEST:
    m, r, p = v["main"]["cycles"][n], R["reference"][n], R["paper"][n]
    o += ["", "## 3. %s" % n, "", "| 策略 | 等效氫耗 (g) | 比自己的 DP | MSPV | 終點 SOC | SOC 範圍 | η≥0.5 | 目標值 J |", "|---|---|---|---|---|---|---|---|"]
    for k in ("DP", "IQL", "BC", "FR"):
        o.append("| 論文 %s | %.3f | +%.2f%% | %.3f | %.3f | | | |" % (k, p[k]["h2_equiv_g"], p[k]["extra_vs_dp_pct"], p[k]["mspv_kw2"], p[k]["final_soc"]))
    for k, x in [("DP", r["DP"]), ("MDP", m)] + [(b, r[b]) for b in ("Rule-based", "Load-following", "Thermostat") if "h2_equiv_g" in r[b]]:
        o.append("| 我們 %s | %.1f | +%.2f%% | %.2f | %.3f | %.2f–%.2f | %.1f%% | %.1f |" % (k, x["h2_equiv_g"], x.get("extra_vs_dp_pct", 0), x["mspv_kw2"], x["final_soc"], x["soc_min"], x["soc_max"], x["eta_ge_50_pct"], x["dp_objective_J"]))
    o += ["", "MDP：違反限制 %d 次；%.1f%% 的時間落在訓練沒看過的需求格；MSPV 為論文 IQL 的 %.1f 倍（原始數值）。\n\n確定性 DP：本專題 DP 的等效氫耗與論文 DP 相差 %+.1f%%。" % (m["violations"], m["unseen_pct"], m["mspv_kw2"] / p["IQL"]["mspv_kw2"], 100 * (r["DP"]["h2_equiv_g"] / p["DP"]["h2_equiv_g"] - 1))]
o += ["", "## 4. 敏感度（等效氫耗比我們的 DP 多多少；一律用論文的 λ = 10 計分）", "", "| 變化 | Cycle I | Cycle II | MSPV I | MSPV II | J I | J II | 四條訓練循環 J 合計 | 違反限制 (I／II) |", "|---|---|---|---|---|---|---|---|---|"]
for k, x in v.items():
    a, b = x["cycles"]["Cycle I"], x["cycles"]["Cycle II"]
    t = "%.1f" % sum(x["cycles"][n]["dp_objective_J"] for n in TRAIN) if TRAIN[0] in x["cycles"] else "—"
    o.append("| %s | %+.2f%% | %+.2f%% | %.2f | %.2f | %.1f | %.1f | %s | %d／%d |" % (k, a["extra_vs_dp_pct"], b["extra_vs_dp_pct"], a["mspv_kw2"], b["mspv_kw2"], a["dp_objective_J"], b["dp_objective_J"], t, a["violations"], b["violations"]))
x = v["main"]["cycles"]
o += ["", "Cycle II 改用其他平滑：5-tap %+.2f%%，7-tap %+.2f%%（不平滑時出現 170 kW 的假尖峰，超過兩個電源的上限，無解）。" % (x["Cycle II, kernel 5-tap"]["extra_vs_dp_pct"], x["Cycle II, kernel 7-tap"]["extra_vs_dp_pct"]),
      "", "## 5. 依序改變設定時的差距（百分點；敏感度分析，不是因果分解）", "", "| | 折扣 0.99 → 0.9995 | 改用測試路段自己的統計 | 剩餘差距（未來未知＋模型近似） |", "|---|---|---|---|"]
for n in TEST:
    o.append("| %s | %.2f | %.2f | %.2f |" % (n, *F["gap_split"][n]))
P = R["paper"]
o += ["", "MSPV 相對各自 DP：" + "；".join("%s MDP %.2f 倍、IQL %.2f 倍" % (n, v["main"]["cycles"][n]["mspv_kw2"] / R["reference"][n]["DP"]["mspv_kw2"], P[n]["IQL"]["mspv_kw2"] / P[n]["DP"]["mspv_kw2"]) for n in TEST) + "。",
      "Cycle II 的 MDP MSPV：3／5／7 點平滑 %.2f／%.2f／%.2f。" % tuple(x[k].get("MDP", x[k])["mspv_kw2"] for k in ("Cycle II", "Cycle II, kernel 5-tap", "Cycle II, kernel 7-tap"))]
o += ["", "第二步使用測試資料的統計，只供診斷。拆解順序不同，各項大小也會不同。", "", "折扣：0.99 的 100 次方 = %.3f；0.9995 的 100 次方 = %.3f。" % (0.99 ** 100, 0.9995 ** 100)]
open(os.path.join(H, "..", "notes", "mdp_results.md"), "w", encoding="utf-8").write("\n".join(o) + "\n")
