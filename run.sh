#!/usr/bin/env bash
# Group 7 · 12/23 現場 Demo（第一位）
#
# 每一步先印出要執行的指令，按 Enter 才執行，方便錄影時控制節奏。
#   步驟 1  訓練：DP-BREM、IPM 攻擊、K=20（δB=20%）、σ=0.06、T=100（約 2 分 20 秒）
#   步驟 2  讀結果檔：read_result.py
#   步驟 3  數值核對：sanity_check.py（約 15 秒）
#   步驟 4  對照表上的那一格：Figure 3 的同一個設定跑 T=1000 的結果，並打開 Figure 3
#
# 用法（在 repo 根目錄）：
#   ./run.sh              一般 Demo，每一步按 Enter 繼續
#   ./run.sh --auto       不暫停，一路跑完（錄備用影片時可用）
#   ./run.sh --backup     不訓練，直接用 12/20 彩排的紀錄和結果檔（現場跑不動時的備案）
#   ./run.sh --no-open    最後不自動打開圖片
#   ./run.sh -T 4 --auto --no-open   只跑 4 輪，測試腳本本身
#
# 現場跑的結果寫到 results/demo/live/ 和 logs/demo_live_*.log（已列在 .gitignore，不會被 commit）。

set -u
cd "$(dirname "$0")" || exit 1

T=100
AUTO=0
BACKUP=0
OPEN=1
while [ $# -gt 0 ]; do
  case "$1" in
    --auto) AUTO=1 ;;
    --backup) BACKUP=1 ;;
    --no-open) OPEN=0 ;;
    -T) shift; T="${1:?-T 後面要接輪數}" ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "不認得的參數：$1（./run.sh --help 看用法）"; exit 1 ;;
  esac
  shift
done

# ---- 外觀 ----
B=$'\e[1m'; DIM=$'\e[2m'; CY=$'\e[1;36m'; YE=$'\e[33m'; GR=$'\e[1;32m'; RD=$'\e[1;31m'; R0=$'\e[0m'
step() { echo; echo "${CY}━━━ $1 ━━━${R0}"; }
show() { echo "${YE}\$ $*${R0}"; }           # 印出要執行的指令
pause() {                                      # 等 Enter；--auto 時不等
  [ "$AUTO" = 1 ] && return 0
  read -r -p "${DIM}⏎ $1${R0}" _
}

# ---- 環境 ----
if [ -z "${VIRTUAL_ENV:-}" ]; then
  for v in .venv "$HOME/.venvs/dpbrem"; do
    if [ -f "$v/bin/activate" ]; then source "$v/bin/activate"; break; fi
  done
fi
if ! command -v python >/dev/null 2>&1; then
  echo "${RD}找不到 python：請先啟用 venv（README 第 2 節）${R0}"; exit 1
fi

TAG="dpbrem_ipm_K20_eps3_T${T}_seed1"
OUT="results/demo/live/${TAG}.p"
LOG="logs/demo_live_${TAG}.log"
REH_P="results/demo/dpbrem_ipm_K20_eps3_T100_seed1.p"
REH_LOG="logs/demo_dpbrem_ipm_K20_eps3_T100_seed1.log"
FIG="results/figures/fig3_compare.png"
CMP="results/summary/fig3_compare.csv"

open_file() {
  local f="$1"
  if grep -qi microsoft /proc/version 2>/dev/null && command -v explorer.exe >/dev/null 2>&1; then
    explorer.exe "$(wslpath -w "$f")" >/dev/null 2>&1 || true   # explorer.exe 成功時也可能回傳 1
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$f" >/dev/null 2>&1 &
  elif command -v open >/dev/null 2>&1; then
    open "$f"
  else
    echo "請手動打開：$f"
  fi
}

# ---- 開場 ----
clear 2>/dev/null || true
echo "${B}DP-BREM 復現 · Group 7 · 現場 Demo${R0}"
echo "設定：DP-BREM（cdp + center_clip，C=1、β=0.9）· IPM 攻擊 · 100 個 client 中 20 個惡意 · σ=0.06 · T=${T} · seed 1"
if [ "$BACKUP" = 1 ]; then
  echo "${YE}備案模式：不訓練，改用 12/20 彩排的紀錄${R0}"
elif [ ! -d data/mnist ]; then
  echo "${YE}注意：data/mnist 不存在，第一次執行會先下載 MNIST（約 12 MB）${R0}"
fi
pause "按 Enter 開始"

# ---- 步驟 1：訓練 ----
if [ "$BACKUP" = 1 ]; then
  step "步驟 1/4  訓練（備案：12/20 彩排的紀錄）"
  show cat "$REH_LOG"
  pause "按 Enter 顯示紀錄"
  sed -n '1,/^device:/p' "$REH_LOG"
  echo "${DIM}...（每 2 輪印一行）${R0}"
  grep -o 't=[0-9]*,  test_loss=[0-9.]*,  test_acc=[0-9.]*%' "$REH_LOG" | awk 'NR%10==1 || NR>=48'
  grep -E '^(Training time|final_acc|saved|Complete)' "$REH_LOG"
  OUT="$REH_P"
else
  step "步驟 1/4  訓練（T=${T}，100 輪約 2 分 20 秒）"
  CMD=(python -u main.py -D mnist --aggregate-method average --privacy-type cdp -sigma 0.06 -R 10
       --client-clip-type center_clip -C 1 -beta 0.9 --attack-type ipm -K 20 -T "$T" --seed 1
       --show-iter-acc --filename "$OUT")
  echo "${YE}\$ python main.py -D mnist --aggregate-method average --privacy-type cdp -sigma 0.06 -R 10 \\${R0}"
  echo "${YE}    --client-clip-type center_clip -C 1 -beta 0.9 --attack-type ipm -K 20 -T ${T} --seed 1 \\${R0}"
  echo "${YE}    --show-iter-acc --filename ${OUT}${R0}"
  pause "按 Enter 開始訓練"
  mkdir -p "$(dirname "$OUT")" logs
  "${CMD[@]}" 2>&1 | tee "$LOG"
  if [ "${PIPESTATUS[0]}" != 0 ] || [ ! -f "$OUT" ]; then
    echo "${RD}訓練失敗。改用備案：./run.sh --backup${R0}"; exit 1
  fi
  echo "${DIM}（終端輸出也存到 ${LOG}）${R0}"
fi

# ---- 步驟 2：讀結果檔 ----
step "步驟 2/4  讀結果檔"
show ls -lh "$OUT"
show python read_result.py "$OUT" --no-curve
pause "按 Enter 執行"
ls -lh "$OUT"
python read_result.py "$OUT" --no-curve

# ---- 步驟 3：數值核對 ----
step "步驟 3/4  數值核對（Eq.(10)–(13) 和噪音，約 15 秒）"
show python sanity_check.py
if [ "$AUTO" = 1 ]; then
  python sanity_check.py
else
  read -r -p "${DIM}⏎ 按 Enter 執行；輸入 s 再按 Enter 改看彩排紀錄${R0}" ans
  if [ "${ans:-}" = "s" ]; then cat logs/demo_sanity_check.log; else python sanity_check.py; fi
fi

# ---- 步驟 4：對照表上的那一格 ----
step "步驟 4/4  對照表上的那一格：同一個設定跑 T=1000"
echo "${YE}\$ grep 'IPM, DP-BREM, eps=3\",deltaB=20%' ${CMP}${R0}"
pause "按 Enter 顯示"
head -1 "$CMP" | sed '1s/^\xEF\xBB\xBF//'
grep 'IPM, DP-BREM, eps=3",deltaB=20%' "$CMP"
echo
python - "$CMP" <<'PYEOF'
import csv, sys
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")):
    if r["setting"] == "IPM, DP-BREM, eps=3" and r["x"] == "deltaB=20%":
        print(f"Figure 3 · IPM · DP-BREM · δB=20% · ε=3（T=1000）")
        print(f"  我們 {float(r['ours']):.4f}   原文 {float(r['paper']):.2f}   差距 {float(r['diff']):+.4f}")
        print(f"  結果檔 {r['files']}")
PYEOF
if [ "$OPEN" = 1 ]; then
  show open "$FIG"
  pause "按 Enter 打開 Figure 3"
  open_file "$FIG"
else
  echo "圖：$FIG"
fi

echo
echo "${GR}Demo 完成${R0}：指令 → log → .p → read_result.py → 對照表上的那一格"
