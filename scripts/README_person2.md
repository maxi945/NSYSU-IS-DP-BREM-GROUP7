# 第二位：Figure 3 + Figure 5（MNIST）一鍵執行

在 VS Code 打開 `C:\Users\User\Documents\Codex\2026-11-23\555\dp-brem-group7`，開終端機（Ctrl+`），輸入：

```
powershell -ExecutionPolicy Bypass -File .\run-person2.ps1
```

- 會自動：檢查 GPU → 防止睡眠 → 跑缺的 24 組（已完成的 9 組 IPM 結果自動沿用）→ 產生 `report_figs/`。
- 中斷後再打同一行即可續跑；跑到一半的那幾組會重跑。
- 筆電請插電、不要蓋上螢幕。
- 只想看還缺什麼：`.\.venv\Scripts\python.exe scripts\jobs.py --dry-run`
- 只重畫圖表：`.\.venv\Scripts\python.exe scripts\plot_compare.py`

輸出：`report_figs/fig3_paper_vs_ours.png`、`fig5_paper_vs_ours.png`、`fig3_fig5_tables.md`、`compare.csv`。
已完成的判斷方式：比對 .p 檔裡存的參數（不看檔名），所以舊的 `*_sigma006_T1000_seed1.p` 也會被認得。
