# 第二位（Figure 3 + Figure 5）一鍵執行：跑完缺的實驗 -> 產生比較圖表
# 用法（在 VS Code 終端機，位置是 dp-brem-group7 資料夾）：
#   powershell -ExecutionPolicy Bypass -File .\run-person2.ps1
# 中途關掉也沒關係：再執行同一行，已完成的會自動跳過（只有跑到一半的那幾組要重來）。
param([int]$Parallel = 1)   # 1 = 一次一組（實測比同時 3 組快）
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path $py)) { Write-Host '找不到 .venv\Scripts\python.exe，請確認你是在 dp-brem-group7 資料夾執行' -ForegroundColor Red; exit 1 }

Write-Host '== 1/4 檢查 GPU 環境 ==' -ForegroundColor Cyan
$cuda = & $py -c "import torch; print(torch.cuda.is_available())" 2>$null | Select-Object -Last 1
if ("$cuda".Trim() -ne 'True') { Write-Host 'GPU 沒有抓到（torch.cuda.is_available() 不是 True），先停下來把畫面貼給 Claude' -ForegroundColor Red; exit 1 }
Write-Host 'GPU OK'

Write-Host '== 2/4 執行期間防止電腦自動睡眠（這個視窗關掉就恢復） ==' -ForegroundColor Cyan
Add-Type -Namespace Group7 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Group7.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null

Write-Host "== 3/4 開始跑實驗（同時 $Parallel 組，已完成的自動跳過）==" -ForegroundColor Cyan
Write-Host '每組約 50～60 分鐘；畫面只在每組完成時更新（done + 剩餘時間估計）。'
& $py -u scripts\jobs.py --parallel $Parallel
$jobsExit = $LASTEXITCODE

Write-Host '== 4/4 產生論文 vs 我們的比較圖表（report_figs 資料夾）==' -ForegroundColor Cyan
& $py scripts\plot_compare.py
[Group7.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null

if ($jobsExit -ne 0) {
    Write-Host '有實驗失敗（看上面 FAILED 的名字，log 在 logs 資料夾）。再執行一次同一行指令，只會補跑失敗的。' -ForegroundColor Yellow
} else {
    Write-Host '全部完成！回到 Claude 說「跑完了」，我會讀取 report_figs 和 results 做分析與投影片。' -ForegroundColor Green
}
