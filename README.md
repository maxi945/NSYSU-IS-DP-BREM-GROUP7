# DP-BREM 復現：NSYSU 資安理論實務 Group 7

本 repo fork 自作者的 [xiaolangu/DP-BREM](https://github.com/xiaolangu/DP-BREM)，論文是 Gu, Li, Xiong, *DP-BREM: Differentially-Private and Byzantine-Robust Federated Learning with Client Momentum*, USENIX Security '25。
這份 README 是第一位（程式復現）給組員的交接文件。作者原本的 README 放在最後面。

---

## 0. 一頁交接

| 項目 | 內容 |
|---|---|
| 共用程式碼 | `https://github.com/maxi945/NSYSU-IS-DP-BREM-GROUP7`。作者原始版本是 commit `ed4675c`（2024-08-04）。Group 7 的修改見第 1 節。跑實驗前用 `git log -1 --format=%h` 記下自己用的 commit。 |
| 環境 | Python 3.11.16、torch 2.15.0（CUDA 13.2）、torchvision 0.29.2、opacus 1.6.0、numpy 2.4.6、scipy 1.17.1、opt_einsum 3.4.0。完整清單在 `requirements.txt`。**不需要** TensorFlow。 |
| 安裝 | `pip install -r requirements.txt`，細節見第 2 節。MNIST 第一次執行時會自動下載到 `data/mnist/`，約 12 MB。 |
| 共同起點（短跑，約 2 分鐘） | 第 3 節的指令：MNIST、DP-BREM、無攻擊、ε=3、T=100、seed 1。 |
| 正式訓練（T=1000） | 第 4 節。DP-BREM 無攻擊在 RTX 4050 Laptop 上跑了 **16 分鐘**，final accuracy **0.9583**，原文 Figure 3 約 0.96。 |
| 結果存在哪 | `results/<figure>/<名稱>.p`，內容是 `[args, result]`。終端輸出存到 `logs/<名稱>.log`。讀取用 `python read_result.py <檔案>`，見第 5 節。 |
| 核對 | `python sanity_check.py` 會用數值檢查資料載入、Eq.(10) 記錄層級裁剪、Eq.(11) 客戶端動量、Eq.(12) 中心化裁剪與加噪、Eq.(13) 更新，以及評估。目前 7/7 通過，見第 7 節。 |
| **12/23 報告交接** | **第 11 節**：目前狀態、第二位和第三位接下來要做的事、還要跑的指令和優先順序、總對照表的建議代表點。 |
| **12/23 第三次報告** | **第 10 節**：每張圖表的指令、結果位置和目前數字；第一位代跑了哪些點；第二、三位還要跑的指令清單（`scripts/jobs_member2_1223.txt`、`scripts/jobs_member3_1223.txt`）；`scripts/plot.py` 出圖。 |

---

## 1. 程式碼版本與 Group 7 的修改

- 作者原始程式：`ed4675cc23128a9e995cf791dddf0e462e287d78`（作者 README 的最後一次更新）。
- Group 7 只改了「跑得起來」和「方便記錄」的部分，**沒有改演算法**。訓練迴圈、裁剪、加噪、攻擊都和作者版本一樣。

| 檔案 | 改了什麼 | 為什麼 |
|---|---|---|
| `data.py` | `import tensorflow` 和 `import tensorflow_federated` 移到 `load_data_femnist()` 裡面才載入 | 原本放在檔案最上面，就算只跑 MNIST 也一定要先裝好 TF＋TFF，而 TFF 很難裝。MNIST 和 CIFAR-10 用不到它們。 |
| `data.py`、`args.py` | 新增 `--data-root`，預設是 `<repo>/data` | 原本寫死成 `../../data/mnist`，是相對於「你在哪個資料夾執行」，換個位置執行就會下載到別處。 |
| `args.py`、`train.py` | 新增 `--seed`。不給的話就和原版一樣，不設種子。給了就固定 Python、numpy 和 torch 的亂數；`-r` 多次執行時，第 r 次用 `seed+r`。 | 原版完全沒有種子，同一條指令每次切分資料、抽樣、加噪都不同，無法回查。 |
| `train.py` | 開始訓練時印出 `device: cuda` 或 `device: cpu` | 確認有沒有用到 GPU。 |
| `main.py` | 輸出資料夾不存在時自動建立。結束時印出 `final_acc` 和存檔位置。 | `final_acc` 就是論文的「0.9T 到 T 之間的平均準確率」，見第 5 節。 |
| 新增 `read_result.py` | 讀取 `.p` 結果檔，印出設定、方法名稱、final_acc 和曲線，也可以輸出 CSV | 讓組員不用自己寫 pickle 讀取程式。 |
| 新增 `privacy_calc.py` | 依論文 Theorem 1 換算 σ 和 ε | 核對加噪參數，第三位做 Figure 4 時也用得到。 |
| 新增 `sanity_check.py` | 把 Algorithm 1 每一步和程式逐一做數值比對 | 見第 7 節。 |
| 新增 `requirements.txt`、`.gitignore` | 固定套件版本；`data/` 不進 git | |
| 新增 `scripts/`（12/20） | `run_queue.py`（排隊同時跑多個實驗）、`plot.py`（出圖和表）、`bench_table3.py`（Table 3 計時）、`draw_dpbrem_plus.py`（DP-BREM⁺ 流程圖）、三人的 `jobs_*.txt` | 12/23 報告用，見第 10 節。都只是呼叫或讀取原本的程式，不改演算法。`plot.py` 需要 matplotlib（已加進 `requirements.txt`）。 |

---

## 2. 環境與安裝

### 已驗證的環境

| 項目 | 版本 |
|---|---|
| OS | Windows + WSL2（Ubuntu 26.04.1 LTS，kernel 6.18） |
| CPU / RAM | Intel i5-13500H / WSL 可用 7.6 GB |
| GPU | NVIDIA GeForce RTX 4050 Laptop 6 GB，driver 592.82 |
| Python | 3.11.16 |
| 套件 | torch 2.15.0+cu132、torchvision 0.29.2+cu132、opacus 1.6.0、opt_einsum 3.4.0、numpy 2.4.6、scipy 1.17.1、tqdm 4.70.1、pyyaml 6.0.4 |

### 安裝步驟（Linux / WSL2，有 NVIDIA GPU）

```bash
git clone https://github.com/maxi945/NSYSU-IS-DP-BREM-GROUP7.git
cd NSYSU-IS-DP-BREM-GROUP7

# 方法 A：uv（快）
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# 方法 B：一般 venv + pip
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 確認 GPU 可用：應印出 True
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 其他平台（未實測，僅供參考）

- **Windows 原生 / NVIDIA driver 較舊**：PyPI 上的 Windows 版 torch 只有 CPU。請先依 <https://pytorch.org/get-started/locally/> 裝對應 CUDA 版本的 torch 和 torchvision，再執行 `pip install opacus==1.6.0 opt_einsum==3.4.0 scipy tqdm pyyaml`。
- **沒有 NVIDIA GPU（含 Mac）**：程式會自動改用 CPU。CPU 速度見第 8 節。
- **Google Colab**：先 `!pip install opacus==1.6.0 opt_einsum`，再照第 3 節執行。Colab 內建的 torch 只要 ≥ 2.6 就符合 opacus 的需求。

---

## 3. 共同起點：短跑指令（請每個人先照原樣跑一次）

**MNIST、DP-BREM、無攻擊、ε=3（σ=0.06）、T=100、seed 1**。除了 `-T` 以外，參數都和正式實驗相同：

```bash
mkdir -p logs
python main.py -D mnist --aggregate-method average --privacy-type cdp -sigma 0.06 -R 10 \
  --client-clip-type center_clip -C 1 -beta 0.9 --attack-type no_attack \
  -T 100 --seed 1 --show-iter-acc --filename results/smoke/dpbrem_noattack_eps3_T100_seed1.p \
  2>&1 | tee logs/smoke_dpbrem_noattack_eps3_T100_seed1.log
```

### 正常執行時你會看到

1. 先印出所有參數（`name_dataset = mnist` … `seed = 1`），接著印出 `device: cuda`。
2. 第一次執行會出現 4 條 MNIST 下載進度條。
3. tqdm 進度條 `xx/100`。在 RTX 4050 上全部約 2 分鐘（訓練 116 秒）；只用 CPU 時會稍慢一些。
4. 有加 `--show-iter-acc` 的話，會每 2 輪印一行 `t=..., test_loss=..., test_acc=...%`，準確率應逐漸上升。
5. 最後幾行：
```
t=97,  test_loss=1.252,  test_acc=73.0%
t=99,  test_loss=1.249,  test_acc=73.0%
Training time: 116 seconds
final_acc (mean of test_acc for t >= 0.9T, 5 points) = 0.7290
saved: results/smoke/dpbrem_noattack_eps3_T100_seed1.p
Complete!
```

不同 GPU、CPU 或 driver 的浮點運算會有些微差異，所以 seed 相同也不保證每一位數字都一樣。準確率在 ±1% 內都算正常。

---

## 4. 正式訓練（T=1000）與耗時

這次正式執行的設定，就是 Figure 3 MNIST 子圖 DP-BREM 在 δB=0% 的那一點：

```bash
python main.py -D mnist --aggregate-method average --privacy-type cdp -sigma 0.06 -R 10 \
  --client-clip-type center_clip -C 1 -beta 0.9 --attack-type no_attack \
  -T 1000 --seed 1 --show-iter-acc --filename results/fig3/dpbrem_noattack_eps3_seed1.p \
  2>&1 | tee logs/fig3_dpbrem_noattack_eps3_seed1.log
```

| 項目 | 結果 |
|---|---|
| 訓練時間（程式印出的 `Training time`） | 947 秒（約 15.8 分）。執行期間我同時在測試安裝套件，速度受到一些干擾；單獨執行時估計約 14.4 分，見第 8 節。 |
| 整體 wall time（含載入資料） | 16 分 02 秒 |
| 峰值記憶體（RSS） | 1.7 GB |
| final_acc（t ≥ 900 的 5 個評估點平均） | **0.9583** |
| 原文 Figure 3（MNIST, ε=3, DP-BREM, δB=0%） | ≈ 0.96（從圖上目測） |
| 結果檔 / log | `results/fig3/dpbrem_noattack_eps3_seed1.p` / `logs/fig3_dpbrem_noattack_eps3_seed1.log` |

各種方法和攻擊的耗時估計，以及可以平行跑幾個，見第 8 節。

---

## 5. 結果存在哪裡、怎麼讀

- **結果檔**：`--filename` 指定的位置，資料夾會自動建立。內容是 `pickle` 存的 `[args, result]`：
  - `args`：這次執行的全部參數（argparse Namespace），可以回查是怎麼跑出來的。
  - `result["t_list"]`：50 個評估輪次，`linspace(1, T-1, 50)`。T=1000 時是 1, 21, 41, …, 999。
  - `result["test_acc"]`、`result["test_loss"]`：全域模型在 10,000 張 MNIST 測試圖上的準確率和 loss。
  - `-r k`（k>1）會用多個 process 跑 k 次，存的是 k 次的平均曲線。
- **final accuracy 的算法（依論文 Sec. 6）**：取 0.9T 到 T 之間的平均準確率。實作上是 `t_list >= 0.9T` 的評估點平均，T=1000 時是 t = 917, 937, 958, 978, 999 這 5 點。`main.py` 結束時會印出來，`read_result.py` 也會算。
- **分享結果**：`results/` 和 `logs/` 底下的正式結果可以直接 commit 進 repo。一個 `.p` 約 2 KB，一個 log 約 65 KB，方便第三位回查。`results/smoke/` 和 `logs/smoke_*` 是短跑測試，已加入 `.gitignore`。
- **命名建議**：`results/<fig3|fig4>/<方法>_<攻擊>_K<惡意數>_eps<ε>_seed<種子>.p`，log 用同樣的名稱放在 `logs/`。例如 `results/fig3/dplfh_ipm_K20_eps3_seed1.p`。
- **讀取**：

```bash
python read_result.py results/fig3/dpbrem_noattack_eps3_seed1.p              # 設定、final_acc、完整曲線
python read_result.py results/fig3/*.p --no-curve --csv results/fig3_summary.csv   # 每檔一行，並輸出 CSV
```

```python
import pickle
args, result = pickle.load(open("results/fig3/dpbrem_noattack_eps3_seed1.p", "rb"))
```

---

## 6. 論文參數和程式參數對照（MNIST）

### 基本參數（論文 Appendix E）

| 論文 | 值 | 程式參數 | 程式預設 | 備註 |
|---|---|---|---|---|
| 客戶端數 n | 100 | `-n` | 100 | |
| 每個客戶端資料量 \|D_i\| | 600 | （由資料切分決定） | 600 | 切分方式和論文略有不同，見第 7 節的差異 1 |
| 迭代次數 T | 1000 | `-T` | 1000 | |
| 學習率 η_t | 從 0.1 線性降到 0.01 | `-lr 0.1 -lrdecay 0.1` | 同 | |
| 記錄層級抽樣率 p | 0.05 | `-p` | 0.05 | Poisson 抽樣，平均 batch 約 30 |
| 客戶端抽樣率 q | 1 | `-q` | 1.0 | |
| 記錄層級裁剪 R | R0=10，線性降到 0.3R0 | `-R 10` | 10 | 衰減寫死在 `train.py` |
| 客戶端裁剪 C | **C0=1**，線性降到 0.3C0 | `-C 1` | **5** | ⚠ 程式預設和論文不同，**一定要寫 `-C 1`** |
| 動量 β | **0.9** | `-beta 0.9` | **0** | ⚠ 程式預設是 0（沒有動量），**一定要寫 `-beta 0.9`** |
| δ | 1e-6 | （只用於換算 ε） | | |

### ε ↔ σ（noise multiplier）

依 Theorem 1 換算（`python privacy_calc.py`，δ=1e-6，T=1000，p=0.05，q=1，|D_i|=600，R/C=10）：

| 論文 ε | σ（`-sigma`） | 用 Theorem 1 算回來的 ε |
|---|---|---|
| 1 | 0.15 | 1.061 |
| 3 | 0.06 | 2.991 |
| 8 | 0.029 | 7.988 |
| inf | 0 | ∞（`-sigma 0`，但**保留** `--privacy-type cdp`/`ldp` 和 `-R 10`） |

- ⚠ **ε=inf 不要用 `--privacy-type no_dp`**。程式在 `no_dp` 時會把 R 設成 -1，連記錄層級裁剪也一起關掉。論文 Figure 4 的 ε=inf 有保留裁剪，只是不加噪。
- 論文說 σ=0 時 DP-BREM 和 DP-LFH 都退化成 LFH，結果相同，所以 ε=inf 可以兩者共用一次執行。
- 三種方法都用上表同一組 σ（論文 Appendix E 只列了一組 σ）。程式中噪音標準差都是 R·σ，只是加的位置不同：DP-BREM 和 DP-FedSGD（`cdp`）由伺服器加在裁剪後的總和上；DP-LFH（`ldp`）由每個客戶端加在已平均的梯度上，對應 Eq.(7)。

### 惡意比例 δB ↔ K

`-K = δB × n`。δB = 10%/20%/30% 對應 `-K 10/20/30`。程式把編號 0…K-1 的客戶端當成惡意客戶端。
攻擊類型 `--attack-type`：`alie`、`ipm`、`lf`、`mtb`，無攻擊用 `no_attack`（K 會自動設成 0）。

### 方法 ↔ 程式參數

共同部分：`-D mnist -R 10 -sigma <σ> -T 1000 --seed <s>`

| 方法 | 參數 | 依據 |
|---|---|---|
| **DP-BREM** | `--aggregate-method average --privacy-type cdp --client-clip-type center_clip -C 1 -beta 0.9` | Algorithm 1：伺服器端加噪、中心化裁剪、客戶端動量 |
| **DP-LFH** | `--aggregate-method average --privacy-type ldp --client-clip-type center_clip -C 1 -beta 0.9` | Eq.(7)：客戶端在梯度上加噪，再算動量；伺服器做中心化裁剪，不加噪 |
| **DP-FedSGD** | `--aggregate-method average --privacy-type cdp --client-clip-type direct_clip -beta 0 -C <?>` | 記錄層級裁剪＋客戶端梯度直接裁剪＋伺服器加噪，沒有動量。⚠ **論文沒有寫 DP-FedSGD 的 C**，Appendix E 的 C 只適用於 DP-BREM 和 DP-LFH。需由第二位決定並記錄，見第 9 節。 |

範例：Figure 3、DP-LFH、IPM、δB=20%、seed 1

```bash
python main.py -D mnist --aggregate-method average --privacy-type ldp -sigma 0.06 -R 10 \
  --client-clip-type center_clip -C 1 -beta 0.9 --attack-type ipm -K 20 \
  -T 1000 --seed 1 --filename results/fig3/dplfh_ipm_K20_eps3_seed1.p 2>&1 | tee logs/fig3_dplfh_ipm_K20_eps3_seed1.log
```

---

## 7. Algorithm 1 ↔ 程式碼對照與核對結果

| Algorithm 1 步驟 / 公式 | 程式位置 | 核對結果（`python sanity_check.py`） |
|---|---|---|
| 資料：100 個客戶端，非 IID，每個 600 張 | `data.py` `load_data_mnist()` | ✅ 100 × 600；每個客戶端平均 4.2 個數字類別（2～6 個）；測試集 10,000 張 |
| Line 2：伺服器以機率 q 抽出 I_t | `train.py` `while True: selected = ...` | q=1 時全部選中（看程式碼確認） |
| 記錄抽樣 D_{i,t}（機率 p） | `data.py` `UniformWithReplacementSampler(sample_rate=p)` | ✅ 平均 batch 30.4（期望 p·\|D_i\|=30） |
| Eq.(10)：ḡ = (1/\|D_{i,t}\|) Σ Clip_R(∇ℓ) | `utils.py` `get_clipped_gradient()`（opacus per-sample gradient＋clip factor＋einsum） | ✅ 和逐筆計算、逐筆裁剪的參考實作相差 < 1e-5（R=10 和 R=0.5 都測過） |
| Eq.(11)：m_t = (1-β)ḡ_t + β m_{t-1} | `train.py` `momen_param.copy_((1-beta)*grad_param + beta*momen_param)` | ✅（差異 2） |
| 所有好客戶端每輪都更新動量 | `train.py` `clients_need_update = good_clients if beta>0` | 看程式碼確認 |
| Eq.(12) 中心化裁剪：Clip_C(m̄_i − m̃_{t-1}) | `train.py` `server_aggregate_average()` → `utils.clip_list_` | ✅ 裁剪後 L2 norm ≤ C，平均值和參考實作一致 |
| Eq.(12) 加噪：(Σ … + N(0, R²σ²I)) / \|I_t\| | `train.py` `server_aggregate_average()` `torch.normal(0, σ·R_t)` 加在總和上再除以 \|I_t\| | ✅ 實測 std 0.006003，理論值 Rσ/\|I_t\| = 0.006 |
| Eq.(13)：θ_t = θ_{t-1} − η_t m̃_t | `train.py` `param.data.add_(-learn_rate * global_momentum)` | ✅ |
| R、C、η 的線性衰減 | `train.py` 迴圈開頭 | 看程式碼確認：R、C 從 1× 降到 0.3×，η 從 1× 降到 lrdecay× |
| 評估：全域模型在測試集上的準確率 | `train.py` `test_model()`，50 個評估點 | ✅ 和手動 argmax 計算一致 |
| 輸出 | `main.py` → pickle `[args, result]` | ✅ `read_result.py` 可讀 |
| 隱私換算 Theorem 1 | 程式不計算 ε，σ 要手動給 | ✅ `privacy_calc.py` 算出 σ=0.15/0.06/0.029 → ε=1.06/2.99/7.99，和 Appendix E 一致 |

### 已確認的程式和論文差異（請第三位放進對照表的「設定差異」）

1. **MNIST 非 IID 切分**：論文 Appendix D 寫「400 個 shard，每個客戶端 4 個」（每 shard 150 張）。程式是 `shard_per_client = 5`，也就是 500 個 shard，每個客戶端 5 個（每 shard 120 張）。每個客戶端一樣是 600 張，但類別數平均是 4.2（程式），按論文的切法則約 3.6。我們**保留作者程式的寫法**，沒有修改。
2. **第一輪動量**：論文 Eq.(11) 在 t=1 時 m_1 = ḡ_1。程式的動量初始值是 0，所以 m_1 = (1-β)ḡ_1 = 0.1ḡ_1。只影響最初幾輪。
3. **Eq.(10) 的分母**用的是當輪實際抽到的 batch 大小 \|D_{i,t}\|，和 Eq.(10) 的寫法相同；Theorem 1 推敏感度時則用期望值 p\|D_i\|。這只是小差異，記錄下來備查。
4. **程式預設值和論文 MNIST 設定不同**：`-C` 預設 5（論文 1），`-beta` 預設 0（論文 0.9）。指令裡一定要明確寫出來。
5. **可重現性**：`--seed` 固定了資料切分、抽樣、客戶端選擇和 DP 噪音。在同一台機器上用同一個 seed 重跑，實測結果完全相同（T=20 測兩次，差異為 0）。換成不同的 GPU、CPU 或 driver，浮點運算順序不同，可能會有小差異。
6. 論文的 final accuracy 是「0.9T～T 的平均」，但程式只在 50 個點評估，所以實際是這 5 個點的平均，不是每一輪的平均。

---

## 8. 給第二位、第三位排實驗用的耗時

以下時間都在第 2 節的 RTX 4050 Laptop 環境測得。`秒/輪` 是不含評估的純訓練時間，用前 20 輪量測；每次評估約 0.6 秒，T=1000 共評估 50 次。

### 單一執行（T=1000）

| 設定（ε=3, σ=0.06, seed 1） | 秒/輪 | T=1000 預估 |
|---|---|---|
| DP-BREM 無攻擊 | 0.84 | 14.4 分（**實測 15.8 分**，見第 4 節） |
| DP-LFH 無攻擊 | 0.98 | 16.8 分 |
| DP-FedSGD 無攻擊（C=1） | 0.79 | 13.6 分 |
| DP-BREM＋ALIE，K=30 | 0.81 | 14.0 分 |
| DP-BREM＋IPM，K=30 | 0.79 | 13.6 分 |
| DP-BREM＋LF，K=30 | 0.59 | 10.4 分 |
| DP-BREM＋MTB，K=10 | 0.87 | 15.1 分 |
| DP-BREM＋MTB，K=30 | 1.29 | **22.0 分**（MTB 每輪要算 K² 個距離，K 越大越慢） |
| DP-FedSGD＋MTB，K=30 | 1.26 | 21.5 分 |
| 只用 CPU（i5-13500H），DP-BREM 無攻擊 | 1.08 | 18.8 分 |

→ **估算時抓一次約 15 分鐘，MTB 且 K=30 抓 22 分鐘。** 模型很小，瓶頸是 Python 迴圈和資料載入，所以只用 CPU 也只慢約 30%；沒有 GPU 也能跑。

### 同時跑多個

| 同時執行數 | 每個的秒/輪 | 總吞吐量 |
|---|---|---|
| 1 | 0.84 | 1× |
| 2 | 0.80–0.83 | 約 2× |
| 3 | 0.86–0.88 | **約 2.9×** |
| 4 | 1.13–1.15 | 約 2.9×，沒有再變快 |

每個 process 大約佔 1.7 GB RAM（RSS）。4 個同時跑時，7.6 GB 中還剩 2.4 GB；GPU 記憶體最多用到 2.8 GB。**建議同時跑 3 個**，這台筆電大約每小時能完成 11 次 T=1000。

> **12/20 補充**：上表是 12/7 機器還沒熱的時候量的。12/20 連續跑時，單跑會從 0.87 慢到約 1.0 秒/輪（筆電發熱），3 個同時跑時每個約 1.16–1.4 倍慢，**實際吞吐量約 2.1–2.6 倍**，不是 2.9 倍。排長時間的實驗時請用比較保守的數字；第 10 節有 48 次正式訓練的實際耗時。現在建議用 `scripts/run_queue.py` 排隊（見 10.6），它在 Windows 上也能用。

```bash
# 例：Figure 3、DP-BREM、IPM，三個 δB 同時跑（在 repo 根目錄、已啟用 venv）
mkdir -p logs
for K in 10 20 30; do
  nohup python main.py -D mnist --aggregate-method average --privacy-type cdp -sigma 0.06 -R 10 \
    --client-clip-type center_clip -C 1 -beta 0.9 --attack-type ipm -K $K -T 1000 --seed 1 --show-iter-acc \
    --filename results/fig3/dpbrem_ipm_K${K}_eps3_seed1.p > logs/fig3_dpbrem_ipm_K${K}_eps3_seed1.log 2>&1 &
done
wait   # 或者關掉終端也沒關係（nohup），之後用 read_result.py 看結果
```

### 實驗量估算（MNIST、1 個 seed）

| 範圍 | 需要跑的次數 | 單跑 | 3 個平行 |
|---|---|---|---|
| Figure 3（ε=3）只做 1 種攻擊：3 方法 × δB {10,20,30}% ＋ 3 個無攻擊 | 12 | 約 3 小時 | 約 1 小時 |
| Figure 3 做滿 4 種攻擊（無攻擊的 3 次可以共用） | 39 | 約 10 小時 | 約 3.5 小時 |
| Figure 4（δB=30%）只做 1 種攻擊：3 方法 × ε {1,3,8,inf}，扣掉和 Figure 3 共用的 ε=3 三次，以及 ε=inf 時 DP-BREM 和 DP-LFH 共用的一次 | 8 | 約 2 小時 | 約 50 分 |
| Figure 4 做滿 4 種攻擊 | 32 | 約 8.5 小時 | 約 3 小時 |

多跑幾個 seed，時間就乘上 seed 數。MTB 在 K=30 時每次多花約 50% 的時間。

---

## 9. 待第二位 / 第三位決定或核對的事項

> **12/20 更新：以下三項都已決定。** DP-FedSGD 用 `-C 1`（第二位 12/8 的 Figure 3 就是這樣跑的）；seed 只用 1；12/23 的〈第三次報告指南〉選定 **IPM 和 MTB** 兩種攻擊。以下保留原本的討論備查。

- **DP-FedSGD 的客戶端裁剪 C**：論文沒寫。可以用 `-C 1`，和 DP-BREM 的 C0 相同；或用程式預設 `-C 5`。選定後在結果表註明。
- **Figure 3 / Figure 4 的 seed 數**：論文沒寫每點跑幾次，也沒寫有沒有平均。建議至少 seed 1；時間夠的話補 seed 2、3。
- **攻擊的選擇**：Figure 3、Figure 4 各有 ALIE、IPM、LF、MTB 四個子圖。時間有限時先挑一個並在報告說明。建議選 IPM：原文三種方法的曲線明顯分開，而且比 MTB 快。ALIE 下 DP-BREM 和 DP-FedSGD 幾乎重疊，比較不出差異。

---

## 10. 12/23 第三次報告：第一位的實驗與工具（branch `member1-12/23`）

> 12/20 起這個分支已合進 main。10.2、10.3 的狀態寫於 12/20 中午，之後第二位跑完了 Figure 5 ε=3；**最新狀態和分工以第 11 節為準**。

範圍依〈12/23 第三次報告指南〉：第一位負責 Table 3、Table 4（MNIST 版）、Figure 5 的 ε=1 部分、`plot.py`、DP-BREM⁺ 流程圖和 Demo。
Table 4 的 C=1 欄、Figure 5 的 R0=10 和 Demo 最後要開的 Figure 3 圖，會用到第二、三位的點。為了不被卡住，**第一位另外代跑了 Figure 3 還缺的 12 次和 Figure 4 的 2 次**（見 10.3）。
全部用同一台 RTX 4050 Laptop、同一個 commit、`--seed 1`，參數照第 6 節；每條指令都明確寫了 `-C` 和 `-beta`。

### 10.1 這個分支新增的東西

| 路徑 | 內容 |
|---|---|
| `scripts/jobs_member1_1223.txt` | 第一位這次跑的 48 次正式訓練（每行一條 `main.py` 參數） |
| `scripts/jobs_member2_1223.txt`、`scripts/jobs_member3_1223.txt` | **第二、三位還要跑的指令**，已扣掉第一位代跑的點（見 10.3） |
| `scripts/run_queue.py` | 照 jobs 檔排隊，同時跑 N 個；已經有 `.p` 的會跳過，中斷後重跑同一條指令就會接著跑 |
| `scripts/plot.py` | 讀 `results/*/*.p` 出 Figure 3/4/5 的圖、Table 3/4/5 的表和「原文／我們／差距」CSV |
| `scripts/bench_table3.py` | Table 3：每輪每個 client 的執行時間 |
| `scripts/draw_dpbrem_plus.py`、`docs/dpbrem_plus_flow.png` | DP-BREM⁺ 三階段流程圖（投影片第 9–10 頁用） |
| `paper_values/` | 原文每張圖表的數值（圖是目測，約 ±0.02），`plot.py` 用它算差距 |
| `results/fig3`、`fig4`、`fig5`、`table3`、`table4` | 結果檔；log 在 `logs/<資料夾>_<名稱>.log` |
| `results/figures/`、`results/summary/` | `plot.py` 產生的圖和表 |
| `results/fig3/*_sigma006_T1000_seed1.p` 和對應 log | 第二位 12/8 在 `figure3-results` 分支跑的 8 次，**原封不動複製過來**，讓這個分支能畫完整的 Figure 3。log 是 PowerShell 的 UTF-16 編碼，GitHub 會顯示成二進位，用 `iconv -f UTF-16 -t UTF-8` 可以讀。 |

### 10.2 每張圖、每張表：設定、結果位置、狀態

截至 12/20 中午。「點數」是原文圖表上的點，同一個點可能同時出現在兩張圖（例如 Figure 3 的 δB=30% 也是 Figure 4 的 ε=3），只跑一次。

| 項目 | 設定（MNIST、seed 1） | 點數（已有／全部） | 誰跑 | 結果 | 狀態 |
|---|---|---|---|---|---|
| Figure 3 | ε=3；IPM、MTB；δB 0/10/20/30%；3 種方法 | **24／24** | 第二位 8 次（12/8），第一位 13 次 | `results/fig3/` | ✅ 完成 |
| Figure 4 | δB=30%；IPM、MTB；ε 1/3/8/∞；3 種方法 | 8／24 | ε=3 共用 Figure 3；ε=1 的 DP-BREM 由第一位跑；**其餘 14 次第三位** | `results/fig4/` | ◐ 等第三位 |
| Figure 5 | DP-BREM；IPM、MTB；δB 20/30%；R0 3/5/10/15；ε 1/3 | 20／32 | ε=1 全部由第一位跑；ε=3 的 R0=10 共用 Figure 3；**其餘 12 次第二位** | `results/fig5/` | ◐ ε=1 完成，ε=3 等第二位 |
| Table 3 | Baseline／FedSGD+DP／DP-BREM／低效率裁剪 × batch 30/60/120 | **12／12** | 第一位 | `results/table3/` | ✅ 完成（10.5） |
| Table 4 | DP-BREM；ε=3；C 0.5/1/2/3/4 × {無攻擊、IPM 10/20%、MTB 10/20%} | **25／25** | 第一位（C=1 共用 Figure 3） | `results/table4/` | ✅ 完成 |
| Table 5 | DP-BREM；ε=3；MTB δB 0/10/20%；q 1/0.8/0.6/0.4/0.2 | 3／15 | q=1 共用 Figure 3；**其餘 12 次第三位** | `results/table5/` | ○ 等第三位 |
| DP-BREM⁺ 流程圖 | 三階段協定 | — | 第一位 | `docs/dpbrem_plus_flow.png` | ✅ 完成（10.9） |
| Demo 彩排 | DP-BREM、IPM、K=20、ε=3、T=100 | — | 第一位 | `results/demo/`、`logs/demo_*.log` | ✅ 完成（10.8） |

`python scripts/plot.py` 最後會列出還缺的點，目前缺 40 點：Figure 4 的 16 點（ε=∞ 的 DP-LFH 用 DP-BREM σ=0 代替，所以只要跑 14 次）、Figure 5 的 12 點、Table 5 的 12 點。

### 10.3 第一位代跑的點（第二、三位不用再跑）

| 原本負責 | 點 | 結果檔 | 為什麼先跑 |
|---|---|---|---|
| 第二位 | Figure 3 的 IPM δB=10%（3 種方法） | `results/fig3/*_ipm_K10_eps3_seed1.p` | IPM 子圖補齊 0/10/20/30%（Demo 要開這張圖）；DP-BREM 這點也是 Table 4 的 C=1 |
| 第二位 | Figure 3 的 MTB δB=10/20/30%（3 種方法） | `results/fig3/*_mtb_K{10,20,30}_eps3_seed1.p` | MTB 子圖；DP-BREM K=10/20 也是 Table 4 的 C=1 |
| 第三位 | Figure 4 的 ε=1、DP-BREM、IPM 和 MTB（K=30） | `results/fig4/dpbrem_{ipm,mtb}_K30_eps1_seed1.p` | 也是 Figure 5 ε=1、δB=30%、R0=10 的點 |

所以**第二位只剩 Figure 5 的 ε=3（12 次）**，**第三位剩 Figure 4 的 14 次和 Table 5 的 12 次**，指令已經寫好：

```bash
# 在 repo 根目錄、已啟用 venv（Windows 用 .venv\Scripts\activate）
python scripts/run_queue.py scripts/jobs_member2_1223.txt -j 3     # 第二位
python scripts/run_queue.py scripts/jobs_member3_1223.txt -j 3     # 第三位
python scripts/run_queue.py scripts/jobs_member3_1223.txt --dry-run   # 只列出還沒跑的
```

`-j` 是同時跑幾個：RAM 16 GB 以上可以用 3，8 GB 用 2。跑完把 `results/<資料夾>/*.p` 和 `logs/` 推上來，再執行 `python scripts/plot.py` 就會出完整的圖表。

### 10.4 目前的結果（seed 1，`final_acc` = t ≥ 0.9T 的 5 個評估點平均）

格式是「我們（原文）」。原文數值是從圖上目測的，本身約有 ±0.02 的誤差。✱ 表示差距超過 0.03，— 表示還沒跑。每一點的數字也在 `results/summary/comparison_all.csv`。

#### Figure 3：ε=3，橫軸是惡意 client 比例 δB

![Figure 3 ours vs paper](results/figures/fig3_compare.png)

| 攻擊、方法 | δB=0% | 10% | 20% | 30% |
|---|---|---|---|---|
| IPM、DP-BREM | 0.958 (0.96) | 0.947 (0.94) | 0.872 (0.92) ✱ | 0.777 (0.75) |
| IPM、DP-FedSGD | 0.946 (0.96) | 0.920 (0.92) | 0.786 (0.84) ✱ | 0.443 (0.54) ✱ |
| IPM、DP-LFH | 0.934 (0.94) | 0.253 (0.10) ✱ | 0.127 (0.10) | 0.098 (0.11) |
| MTB、DP-BREM | 0.958 (0.96) | 0.951 (0.95) | 0.936 (0.90) ✱ | 0.501 (0.70) ✱ |
| MTB、DP-FedSGD | 0.946 (0.96) | 0.928 (0.91) | 0.883 (0.83) ✱ | 0.381 (0.37) |
| MTB、DP-LFH | 0.934 (0.93) | 0.093 (0.07) | 0.151 (0.07) ✱ | 0.115 (0.05) ✱ |

- 24 點有 15 點和原文差距在 ±0.03 以內。
- **方法排序和原文一致**：δB=10/20/30% 在兩種攻擊下，6 個組合全部是 DP-BREM > DP-FedSGD > DP-LFH。
- **DP-LFH 在 δB=10% 就崩潰**，IPM 剩 0.253、MTB 剩 0.093，和原文一樣。DP-LFH 是每個 client 自己加噪（LDP），雜訊太大，中心化裁剪分不出哪些更新是惡意的。
- **最大的差距是 MTB δB=30% 的 DP-BREM**：我們 0.501，原文 0.70。它仍然比 DP-FedSGD（0.381）好，但兩者的差距比原文小。同一個設定在 ε=1 也偏低（0.336，原文 0.58），而 ε=1 把 R0 改成 5 就有 0.553（原文 0.58），見 Figure 5。可能原因如下，都還沒驗證：
  1. 只跑了 1 個 seed，而 δB=30% 接近 DP-BREM 撐得住的上限，結果容易受隨機性影響。IPM δB=30% 在 ε=1、R0=10 反而比原文高（0.530，原文 0.39），也表示這附近的點變異很大。
  2. 非 IID 切分和論文不同（第 7 節）。
  3. MTB 攻擊的實作細節。

  要確認的話，可以替 MTB δB=30% 的 DP-BREM 補跑 seed 2、3，每次約 35 分鐘。

#### Figure 4：δB=30%，橫軸是隱私預算 ε（8／24 點，其餘等第三位）

![Figure 4 ours vs paper](results/figures/fig4_compare.png)

| 攻擊、方法 | ε=1 | ε=3 | ε=8 | ε=∞ |
|---|---|---|---|---|
| IPM、DP-BREM | 0.530 (0.55) | 0.777 (0.75) | — (0.76) | — (0.75) |
| IPM、DP-FedSGD | — (0.47) | 0.443 (0.54) ✱ | — (0.54) | — (0.54) |
| IPM、DP-LFH | — (0.11) | 0.098 (0.11) | — (0.10) | — (0.79)，σ=0 時等於 DP-BREM |
| MTB、DP-BREM | 0.336 (0.58) ✱ | 0.501 (0.70) ✱ | — (0.70) | — (0.71) |
| MTB、DP-FedSGD | — (0.31) | 0.381 (0.37) | — (0.37) | — (0.47) |
| MTB、DP-LFH | — (0.04) | 0.115 (0.05) ✱ | — (0.09) | — (0.71)，σ=0 時等於 DP-BREM |

#### Figure 5：DP-BREM，橫軸是記錄層級裁剪上限 R0（ε=1 完成，ε=3 等第二位）

![Figure 5 ours vs paper](results/figures/fig5_compare.png)

| 攻擊、ε、δB | R0=3 | R0=5 | R0=10 | R0=15 |
|---|---|---|---|---|
| IPM、ε=1、30% | 0.504 (0.55) ✱ | 0.602 (0.51) ✱ | 0.530 (0.39) ✱ | 0.189 (0.15) ✱ |
| IPM、ε=1、20% | 0.718 (0.70) | 0.793 (0.78) | 0.772 (0.80) | 0.526 (0.54) |
| MTB、ε=1、30% | 0.472 (0.40) ✱ | 0.553 (0.58) | 0.336 (0.57) ✱ | 0.170 (0.11) ✱ |
| MTB、ε=1、20% | 0.811 (0.74) ✱ | 0.891 (0.89) | 0.885 (0.80) ✱ | 0.707 (0.67) ✱ |
| IPM、ε=3、30% | — (0.59) | — (0.67) | 0.777 (0.75) | — (0.78) |
| IPM、ε=3、20% | — (0.74) | — (0.84) | 0.872 (0.92) ✱ | — (0.94) |
| MTB、ε=3、30% | — (0.43) | — (0.61) | 0.501 (0.70) ✱ | — (0.70) |
| MTB、ε=3、20% | — (0.75) | — (0.88) | 0.936 (0.90) ✱ | — (0.91) |

- ε=1 的 16 點只有 6 點在 ±0.03 內，但**曲線形狀和原文一樣**：
  - R0=15 在 4 條線上都最低（δB=30% 只剩 0.19、0.17，原文 0.15、0.11）。
  - R0 太小（3）也會變差，最好的點落在 R0=5 或 10。
  - 這就是原文說的取捨：R0 小，每筆資料的梯度被裁掉太多（偏差大）；R0 大，噪音 N(0, R²σ²) 跟著變大。ε=1 時 σ=0.15 本來就大，所以 R0=15 會整個崩掉。
- δB=20% 的 IPM 4 點全部在 ±0.03 內。差距大的點集中在 δB=30%，有高有低，原因和 Figure 3 的討論相同。

#### Table 4：客戶端裁剪上限 C（DP-BREM，MNIST ε=3）

原文 Table 4 是 FEMNIST、ε=4，資料集不同，只能比較趨勢。

| δB | C=0.5 | C=1 | C=2 | C=3 | C=4 | 原文（FEMNIST）最佳 C |
|---|---|---|---|---|---|---|
| 0% | **0.959** | 0.958 | 0.958 | 0.958 | 0.958 | 1 |
| IPM 10% | **0.947** | **0.947** | 0.944 | 0.943 | 0.943 | 2 |
| IPM 20% | 0.845 | **0.872** | 0.849 | 0.833 | 0.803 | 2 |
| MTB 10% | 0.951 | **0.951** | 0.950 | 0.950 | 0.950 | 1 |
| MTB 20% | 0.927 | **0.936** | 0.932 | 0.929 | 0.931 | 0.5 |

- **C=1（論文給 MNIST 的值）在 5 列中有 4 列最好或並列最好**。無攻擊那列 C=0.5 只多 0.001，在誤差範圍內。原文 FEMNIST 的最佳值落在 0.5–2，結論相同：C 不能太大，也不能太小。
- **只有 IPM 20% 對 C 很敏感**：C=1 是 0.872，C=4 掉到 0.803。中心化裁剪限制每個 client 和上一輪動量的距離不超過 C，所以惡意 client 能造成的偏移大約和 K·C 成正比，C 越大，IPM 的大幅反向更新放進來越多。C=0.5 則連正常 client 也被裁掉太多，降到 0.845。
- **C≥3 時幾乎沒有作用**：C=3 和 C=4 的整條曲線最多只差 0.0009（無攻擊和 IPM 10%），這只是 GPU 非決定性運算的誤差。代表在 MNIST 上，正常 client 的 ‖m̄ᵢ − m̃ₜ₋₁‖ 幾乎都小於 3，裁剪不會啟動。原文完整的兩張表在 `results/summary/table4.md`。

#### Table 5：client 抽樣率 q（等第三位）

σ 會跟著 q 調整，讓 ε 維持 3：q = 0.8／0.6／0.4／0.2 對應 σ = 0.049／0.038／0.028／0.018，已用 `privacy_calc.py` 核對。指令在 `scripts/jobs_member3_1223.txt`。目前只有 q=1 的 3 點（共用 Figure 3）：δB 0% 0.958、10% 0.951、20% 0.936。原文 Table 5 是 CIFAR-10、ε=2。

### 10.5 Table 3：執行時間

指令：`python scripts/bench_table3.py`。每種設定訓練 30 輪、不做評估，丟掉前 5 輪，取「每輪時間 ÷ client 數 100」。

- 前三種做法輪流各跑 3 次，取中位數。筆電溫度升高後會慢幾 %，第一次只跑 1 次時，甚至量到負的額外開銷（`results/table3/table3_pass1.csv`）。
- 低效率裁剪很慢，而且差距很大，只跑 1 次。
- 原始數據在 `results/table3/table3.csv`，裡面也有每一次的值（`all_ms` 欄）。

每輪每個 client 的執行時間（ms），括號內是相對 Baseline 多出的百分比：

| batch（p） | Baseline（FedSGD） | FedSGD+DP（efficient） | DP-BREM（DP+robust） | FedSGD+DP（inefficient） |
|---|---|---|---|---|
| 30（0.05） | 8.31 | 8.81（+6.0%） | 9.46（+13.8%） | 64.10（×7.7） |
| 60（0.1） | 10.21 | 10.79（+5.7%） | 10.99（+7.7%） | 117.52（×11.5） |
| 120（0.2） | 14.20 | 15.42（+8.6%） | 15.57（+9.6%） | 227.82（×16.0） |
| 原文 30 | 11.80 | 13.31（+12.8%） | 13.72（+16.3%） | 41.06（×3.5） |
| 原文 60 | 18.23 | 19.79（+8.6%） | 20.27（+11.2%） | 76.70（×4.2） |
| 原文 120 | 31.22 | 33.18（+6.3%） | 33.70（+7.9%） | 149.32（×4.8） |

我們用 RTX 4050 Laptop，原文用 Tesla P100。

- **結論和原文一致**：
  - DP 的額外開銷只有 6–9%。
  - DP-BREM 再加上客戶端動量和中心化裁剪，比 FedSGD+DP 多 0.15–0.65 ms，總共 +8–14%。在三種 batch 大小下，排序都是 Baseline < FedSGD+DP < DP-BREM。
  - 逐筆裁剪的低效率寫法慢了一個數量級。
- **低效率寫法的倍數比原文大**（我們 ×7.7–16，原文 ×3.5–4.8）：
  - 它每筆資料各做一次 backward，時間和 batch 大小成正比：我們每筆約 1.9 ms（64→118→228），原文約 1.2 ms。
  - 我們的 Baseline 比原文快 30–55%，所以倍數被放大。逐筆迴圈的瓶頸在 GPU kernel 啟動和 Python 迴圈，新 GPU 幫不上忙。
- **我們的 DP 額外開銷比原文小，原因是程式結構**：`data.py:380` 一律把模型包成 opacus 的 `GradSampleModule`，所以連沒有 DP 的 Baseline 也在算逐筆梯度。我們量到的額外開銷只剩「逐筆裁剪＋加噪」，不含「算逐筆梯度」那一段。原文的 Baseline 可能是一般的 backward，這一點論文沒有寫。
- 每次重量的差異（例如 batch 120 的 DP-BREM 三次是 15.57、15.15、17.61）和 DP 的額外開銷同一個數量級，所以百分比只能看大概，不要比到個位數。

### 10.6 工具怎麼用

```bash
source ~/.venvs/dpbrem/bin/activate        # 或 source .venv/bin/activate
python scripts/run_queue.py scripts/jobs_member1_1223.txt -j 3   # 排隊跑；log 寫到 logs/<資料夾>_<名稱>.log
python scripts/plot.py                                          # 出圖出表，最後列出還缺哪些點
python scripts/bench_table3.py                                  # Table 3，約 40 分鐘，跑的時候不要開其他實驗
python scripts/draw_dpbrem_plus.py                              # 重畫 docs/dpbrem_plus_flow.png
```

`plot.py` 的輸出：

| 檔案 | 內容 |
|---|---|
| `results/figures/fig{3,4,5}_ours.png` | 只有我們的結果，版面和原文一樣，Y 軸 0–1。投影片右邊「Ours」用這張 |
| `results/figures/fig{3,4,5}_compare.png` | 我們（實線、實心點）和原文（虛線、空心點）畫在一起，同一個方法同一個顏色 |
| `results/summary/fig{3,4,5}_compare.csv`、`comparison_all.csv` | 每一點的原文值、我們的值、差距、是否在 ±0.03 內（給第三位做總對照表） |
| `results/summary/table{3,4,5}.md`、`.csv` | 表格；每列最佳值是粗體 |
| `results/summary/all_runs.csv` | 每個 `.p` 一行 |

- 三種方法在所有圖上固定顏色和標記：DP-BREM 藍色圓點、DP-FedSGD 橘色方塊、DP-LFH 綠色三角形。Figure 5 只有 DP-BREM，所以改用顏色深淺表示 δB（淺藍 20%、深藍 30%）。
- `plot.py` 用 `.p` 裡存的參數判斷是哪一點，不看檔名，所以第二位的 `..._sigma006_T1000_seed1.p` 和我們的 `..._eps3_seed1.p` 都能讀。同一個設定有多個 seed 時，會畫平均值，標題會寫 seed 數。
- `.p` 是 pickle，讀別人的檔案理論上可能執行任意程式。`plot.py` 只允許建立 `argparse.Namespace` 和 numpy 陣列，其他一律拒絕。

### 10.7 實際耗時

機器：RTX 4050 Laptop（6 GB），Windows 11 + WSL2，同時跑 3 個。

| 階段 | 時間 | 長度 |
|---|---|---|
| Table 3 第一次量測 | 12/20 04:15–04:41 | 26 分 |
| 48 次正式訓練 | 12/20 04:41–11:06 | **6 小時 25 分**，0 次失敗 |
| Table 3 重量（每種做法 3 次取中位數） | 12/20 11:07–11:45 | 38 分 |
| Demo 彩排（T=100 + `read_result.py` + `sanity_check.py`） | 12/20 11:45–11:47 | 2 分 40 秒 |

- 事前估計 48 次加 Table 3 共 6.8 小時，實際 6 小時 51 分。
- 48 次各自的耗時加起來是 1136 分鐘（18.9 小時），每次平均 23.7 分鐘。

同時跑 3 個時，每次 T=1000 的耗時：

| 設定 | 每次（分鐘） | 範例 |
|---|---|---|
| 無攻擊、IPM（任何 δB、R0、C） | 17–21，中位數 19 | Table 4 的無攻擊和 IPM 共 12 次都在 17–20 |
| MTB δB=10% | 21–24 | |
| MTB δB=20% | 26–32 | |
| MTB δB=30% | 33–36 | 最慢的是 DP-LFH 36.4 |

所以同時跑 3 個時，實際吞吐量約為單獨跑一個（無攻擊 15.8 分鐘）的 3 × 15.8 / 19 ≈ **2.5 倍**。

第二、三位剩下的量，如果在這台筆電上用同樣方式跑：
- 第二位 12 次約 **1.7 小時**。
- 第三位 26 次約 **3–3.5 小時**。Table 5 的 q<1 每輪只有 qn 個 client，會比較快。

第二位那台電腦單獨跑一次要 49–60 分鐘，逐一跑 12 次約 12 小時以上。

### 10.8 Demo 腳本（第一位，2 分 30 秒）

設定：DP-BREM、IPM、K=20（δB=20%）、σ=0.06、T=100。12/20 彩排時訓練本身花 **130 秒**，加上載入約 2 分 20 秒。

**用 `./run.sh` 跑最簡單**。它會先印出每一步要執行的指令，按 Enter 才執行，錄影時可以自己控制節奏：

| 指令 | 用途 |
|---|---|
| `./run.sh` | 正式 Demo：訓練 → `read_result.py` → `sanity_check.py`（可輸入 `s` 改看彩排紀錄）→ 對照表那一格 → 打開 `fig3_compare.png` |
| `./run.sh --auto` | 不暫停一路跑完，錄備用影片時用 |
| `./run.sh --backup` | 不訓練，改秀 12/20 彩排的 log 和 `.p`。現場跑不動時用 |
| `./run.sh -T 4 --auto --no-open` | 只跑 4 輪，約 30 秒，用來測試腳本 |

現場跑出來的檔案寫到 `results/demo/live/` 和 `logs/demo_live_*.log`，已經列在 `.gitignore`。在 WSL 上，圖片用 Windows 的預設看圖程式打開。

下面是 `run.sh` 實際執行的指令，不用腳本時照著手動貼上：

```bash
source ~/.venvs/dpbrem/bin/activate
cd NSYSU-IS-DP-BREM-GROUP7
# 0:00 貼上這條並執行，邊跑邊講參數：cdp + center_clip + C=1 + β=0.9 就是 DP-BREM；IPM、K=20 是 20 個惡意 client
python main.py -D mnist --aggregate-method average --privacy-type cdp -sigma 0.06 -R 10 \
  --client-clip-type center_clip -C 1 -beta 0.9 --attack-type ipm -K 20 -T 100 --seed 1 \
  --show-iter-acc --filename results/demo/dpbrem_ipm_K20_eps3_T100_seed1.p
# 2:20 訓練結束後
python read_result.py results/demo/dpbrem_ipm_K20_eps3_T100_seed1.p --no-curve
# 2:30 打開 results/figures/fig3_compare.png，指出 IPM 子圖 δB=20% 的 DP-BREM：正式 T=1000 是 0.872（原文 0.92）
# 時間夠才現場跑（彩排時 14 秒），不夠就秀 logs/demo_sanity_check.log
python sanity_check.py
```

**彩排結果**（`logs/demo_*.log`；換一台電腦或 GPU 時，數字可能差 1–2%）：

| 步驟 | 應該看到 |
|---|---|
| `main.py` 開頭 | 參數清單，例如 `attack_type = ipm`、`num_bad_clients = 20`、`max_client_clip_norm = 1.0`、`client_momentum = 0.9`，再來是 `device: cuda` |
| 訓練中 | 每 2 輪印一次。前 13 輪都停在 9–10%，t=15 開始上升，t=21 是 18.5%，t=41 是 29.8%，t=71 是 40.7%，t=99 是 44.0% |
| `main.py` 結尾 | `Training time: 130 seconds`、`final_acc (mean of test_acc for t >= 0.9T, 5 points) = 0.4391`、`saved: results/demo/...p` |
| `read_result.py` | `method=DP-BREM  privacy=cdp  sigma=0.06  R=10.0  C=1.0  beta=0.9  attack=ipm  K=20/100  T=100`，`final_acc = 0.4391`，`last_acc (t=99) = 0.4399` |
| `sanity_check.py` | 7 行 `[PASS]`，最後一行 `7/7 checks passed` |

講解時要提醒三件事：
- **T=100 只是展示**：σ=0.06 只跑 100 輪時 ε 約 0.85，不是 3，所以 0.439 不能和原文比。
- **同樣 100 輪、沒有攻擊時是 0.729**（第 3 節），所以有 20% 惡意 client 時，前 100 輪明顯學得比較慢。
- **正式 1000 輪的結果是 0.872**，就是 Figure 3 上的那一點。

**同機同 seed 重跑（投影片第 6 頁、Q&A「只跑一個 seed 可靠嗎」）**：12/20 在同一台筆電上把 Demo 指令再跑一次，final_acc 仍是 0.4391，但 50 個評估點中有 4 點差 0.0001（等於 1 張測試圖片），test_loss 最多差 7×10⁻⁶。這是 GPU 浮點運算的非決定性造成的。所以應該說「同機同 seed 重跑的結果相同到小數第 4 位」，不要說「完全相同」。Table 4 的 C=3 和 C=4 曲線最多差 0.0009，也是同一個量級。

**投影片第 4 頁要放的電腦規格**：RTX 4050 Laptop 6 GB、Windows 11 + WSL2、Python 3.11.16、torch 2.15.0+cu132、opacus 1.6.0。CPU 和 RAM 請報告的人自己填。

**備用預錄影片**：照上面的指令錄一次螢幕，約 2 分 40 秒。現場跑不動時改播影片。

### 10.9 DP-BREM⁺（投影片第 9–10 頁）

![DP-BREM+ three-phase protocol](docs/dpbrem_plus_flow.png)

- **為什麼要 DP-BREM⁺**：DP-BREM 假設伺服器可信，伺服器會看到每個 client 的動量。DP-BREM⁺ 假設伺服器在隱私上是惡意的，client 也有少數是惡意的，但它算出來的仍然是 Eq.(12) 的 Σ Clip_C(m̄ᵢ − m̃ₜ₋₁) + N(0, R²σ²I)，所以隱私和魯棒性保證都和 DP-BREM 一樣。
- **Phase 1 安全輸入驗證（EIFFeL）**：client 把 zᵢ = Clip_C(m̄ᵢ − m̃ₜ₋₁) 和「zᵢ 合法」的證明用 Shamir 秘密分享分給其他 client；其他 client 在分享值上算出證明摘要交給伺服器；伺服器重建摘要並檢查 Valid(zᵢ) = (‖zᵢ‖ ≤ C)，得到合法輸入集合 I_Valid。伺服器全程看不到 zᵢ 本身。
- **Phase 2 安全噪音產生**：每個 client 產生 l 個隨機位元並分享出去，全部 XOR 起來就是一個 [0,1] 均勻亂數的二進位小數；再用 MPC 做 Box–Muller 轉換，a = √(−2 ln u)·cos 2πv、b = √(−2 ln u)·sin 2πv，乘上 Rσ。最後每個 client 拿到的只是高斯噪音 ξ 的一份分享值，沒有人知道或能控制 ξ。
- **Phase 3 合併**：因為 Shamir 分享是線性的，每個 client 在本地把合法輸入的分享值和噪音的分享值加起來交給伺服器，伺服器只重建出 Σ zᵢ + ξ。
- **複雜度**（原文 Sec. 5.2）：有輸入驗證的安全聚合每個 client O(mnd)、伺服器 O(n² + md·min{n, m²})；安全噪音產生全部 client 合計 O(mnd)。n 是 client 數，m 是惡意 client 數，d 是模型維度。
- **為什麼原文沒有另外做實驗**：DP-BREM⁺ 算出的聚合值和噪音分布都和 DP-BREM 相同，訓練出的模型分布一樣，所以準確率就是 DP-BREM 的結果；差別只在密碼協定的成本。

---

## 11. 12/23報告交接

截至 12/20 17:30。main 已經包含第一位 `member1-12/23` 分支的全部內容，包括 48 次訓練、Table 3、`scripts/plot.py` 和 Demo 用的 `run.sh`。第 10 節是第一位實驗的細節，**這一節只講現在還缺什麼、誰做、怎麼做**。第 10.2、10.3 節寫的「等第二位」已經過時，以這一節為準。

### 11.1 目前狀態

| 項目 | 點數（已有／全部） | 結果在哪 | 還要做什麼 | 誰 |
|---|---|---|---|---|
| Figure 3 | **24／24** | main `results/fig3/` | 分析、第 11–13 頁投影片 | 第二位 |
| Figure 4 | 8／24 | main `results/fig4/` | **跑 14 次**、第 17–19 頁投影片 | 第三位 |
| Figure 5 | **32／32** | ε=1 在 main `results/fig5/`；ε=3 的 12 次在 `figure3-results` 分支，**還沒合進 main** | 合併後重畫，第 14 頁投影片 | 第一位合併，第二位分析 |
| Table 3 | **12／12** | main `results/table3/` | — | 第一位（已完成） |
| Table 4 | **25／25** | main `results/table4/` | 分析、第 15 頁投影片 | 第二位 |
| Table 5 | 3／15 | main `results/table5/`（q=1 共用 Figure 3） | **跑 12 次**、第 20–21 頁投影片 | 第三位 |
| 總對照表、設定差異、結論 | — | — | 第 22–24 頁 | 第三位 |

**剩下的訓練只有第三位的 26 次**（11.3）。第二位不需要再跑任何訓練。

### 11.2 第二位：實驗已全部完成，接下來做第 11–16 頁

**不要再跑 `scripts/jobs_member2_1223.txt`。** 這份清單的工作你已經在自己的分支跑完了，但兩邊的檔名順序不同：清單寫的是 `..._eps3_R3_seed1.p`，你的檔案是 `..._R3_eps3_seed1.p`。`run_queue.py` 只靠檔名判斷有沒有跑過，所以會把 12 次全部重跑。`plot.py` 讀的是 `.p` 裡存的參數，兩種檔名都認得。

你 12/20 推上 `figure3-results` 的內容（`3f20540`、`b27606c`）：

| 內容 | 和 main 的關係 |
|---|---|
| Figure 5 ε=3 的 12 次（`results/fig5/`、`logs/fig5_*`） | main 沒有，是新的 |
| Figure 3 IPM δB=10% 和 MTB 的 12 次 | 第一位 12/20 也跑了同樣的 12 點，**檔名完全相同**，合併時會衝突 |
| `byzantine_attacks.py` 的 MTB 距離計算改成向量化 | 數學上和原本的兩兩迴圈相同，只差浮點運算順序；main 目前仍是作者原本的寫法 |
| `paper_values/fig3.csv`、`fig5.csv`、`table4.csv` | 和第一位各自從圖上抄的數值逐點比對，**完全相同**，只有欄位名稱不同。兩個人獨立讀圖得到一樣的值，可以當讀圖沒有讀錯的佐證 |
| `scripts/jobs.py`、`plot_compare.py`、`run-person2.ps1`、`report_figs/` | 不衝突 |

衝突由第一位（maxi945）在合併時處理，你不用動。合併後執行 `python scripts/plot.py`，`results/figures/fig5_*.png` 就會加上 ε=3 的線。在那之前，第 14 頁可以先用你自己的 `report_figs/fig5_paper_vs_ours.png`。

#### Figure 5 ε=3 的結果

以下是你的 12 次，R0=10 那一欄沿用 Figure 3 的點。格式是「我們（原文）」，✱ 表示和原文差超過 0.03。

| 攻擊、ε、δB | R0=3 | R0=5 | R0=10 | R0=15 |
|---|---|---|---|---|
| IPM、ε=3、30% | 0.520 (0.59) ✱ | 0.691 (0.67) | 0.777 (0.75) | 0.792 (0.78) |
| IPM、ε=3、20% | 0.730 (0.74) | 0.822 (0.84) | 0.872 (0.92) ✱ | 0.904 (0.94) ✱ |
| MTB、ε=3、30% | 0.459 (0.43) | 0.437 (0.61) ✱ | 0.501 (0.70) ✱ | 0.491 (0.70) ✱ |
| MTB、ε=3、20% | 0.786 (0.75) ✱ | 0.894 (0.88) | 0.936 (0.90) ✱ | 0.939 (0.91) |

- **原文的規律有重現：ε 越小，最好的 R0 越小。** ε=1 時 4 條線都在 R0=5 最好（10.4 節）；ε=3 時 4 條線都在 R0=10 或 15 最好。原因是噪音是 N(0, R²σ²)：ε=1 的 σ=0.15 比 ε=3 的 0.06 大，R0 大時噪音放大得更多。
- δB 的影響只在 MTB ε=3 看得到：30% 時 R0=10 最好，20% 時 R0=15 最好。IPM 兩條線都是 R0=15 最好。

#### 同一設定在兩台電腦各跑一次

重疊的 12 點，參數和 seed 都相同。第二位的電腦是 Windows，第一位是 RTX 4050 + WSL2。

| 設定（ε=3） | 第二位 | 第一位（main） | 差 |
|---|---|---|---|
| DP-BREM、IPM 10% | 0.9464 | 0.9471 | 0.0007 |
| DP-BREM、MTB 10% | 0.9512 | 0.9509 | 0.0003 |
| DP-BREM、MTB 20% | 0.9348 | 0.9358 | 0.0010 |
| DP-BREM、MTB 30% | 0.5435 | 0.5009 | **0.0426** |
| DP-FedSGD、IPM 10% | 0.9208 | 0.9201 | 0.0007 |
| DP-FedSGD、MTB 10% | 0.9283 | 0.9277 | 0.0006 |
| DP-FedSGD、MTB 20% | 0.8839 | 0.8831 | 0.0008 |
| DP-FedSGD、MTB 30% | 0.3917 | 0.3808 | 0.0109 |
| DP-LFH、IPM 10% | 0.2411 | 0.2526 | 0.0115 |
| DP-LFH、MTB 10% | 0.0951 | 0.0926 | 0.0025 |
| DP-LFH、MTB 20% | 0.0850 | 0.1506 | **0.0656** |
| DP-LFH、MTB 30% | 0.0527 | 0.1153 | **0.0626** |

- **12 點中有 7 點差距 ≤ 0.003。** 差距大的點都在不穩定的設定：一種是 MTB δB=30%，一種是 DP-LFH 已經崩潰、準確率只剩 0.05–0.25 的點。原因是兩台電腦的 GPU 浮點運算順序不同，MTB 還多了向量化帶來的差異。這些小差異在穩定的設定會被吸收，在不穩定的設定則會被放大。
- **MTB δB=30% 的 DP-BREM 在兩台電腦上都遠低於原文的 0.70**（0.544、0.501），所以這個落差不只是機器誤差。Q&A 被問到時可以用這張表回答。
- main 的圖表（10.4 節）目前用的是第一位那份。合併時建議保留第一位的版本，因為 Figure 4、Figure 5 ε=1 和 Table 4 也是在同一台電腦上跑的。第二位那 12 份另外放到 `crosscheck/member2_fig3/`，不放在 `results/` 底下，免得 `plot.py` 把它們當成重複的點。最後怎麼放由 maxi945 決定。

#### 第 11–16 頁的材料

| 頁 | 圖或表 | 重點數字 |
|---|---|---|
| 11 Figure 3 設定 | 第 6 節「δB ↔ K」 | ε=3（σ=0.06），K=10/20/30 對應 δB=10/20/30% |
| 12 Figure 3 結果 | 右邊（Ours）：`results/figures/fig3_ours.png`；左邊（Paper）：從論文 PDF 截 Figure 3 的 MNIST 子圖；`fig3_compare.png` 把兩邊疊在同一張 | δB=10/20/30% × 兩種攻擊共 6 個組合，**全部是 DP-BREM > DP-FedSGD > DP-LFH**，和原文相同 |
| 13 Figure 3 數值 | `results/summary/fig3_compare.csv` 或 10.4 節的表 | δB=30%：IPM 0.777／0.443／0.098（原文 0.75／0.54／0.11），MTB 0.501／0.381／0.115（原文 0.70／0.37／0.05），依序是 DP-BREM、DP-FedSGD、DP-LFH |
| 14 Figure 5 | 合併後用 `results/figures/fig5_ours.png`，之前用 `report_figs/fig5_paper_vs_ours.png` | ε=1 最好的 R0 是 5，ε=3 是 10–15 |
| 15 Table 4 | `results/summary/table4.md`（每列最佳值已經是粗體） | C=1 在 5 列中有 4 列最好或並列最好；IPM 20% 從 C=1 的 0.872 掉到 C=4 的 0.803 |
| 16 小結 | 10.4 節的分析 | |

指南「分析時要回答的問題」，用我們的數字回答：

1. **δB 從 0% 到 30%，各掉多少百分點？**
   - IPM：DP-BREM −18.1（原文 −21），DP-FedSGD −50.3（−42），DP-LFH −83.5（−83）。
   - MTB：DP-BREM −45.7（原文 −26），DP-FedSGD −56.5（−59），DP-LFH −81.8（−88）。
   - 兩種攻擊的排名都和原文相同。和原文差最多的是 MTB 的 DP-BREM。
2. **DP-LFH 在 δB=10% 就崩潰了嗎？** 是。IPM 剩 0.253，MTB 剩 0.093。
3. **為什麼 DP-BREM 比較穩？** 這題是原理說明，見第 2 頁和第 7 節。
4. **Figure 5 的最佳 R0 規律有沒有重現？** 上面的表：ε 這部分有重現，δB 這部分只有 MTB 看得到。
5. **Table 4「IPM 偏好大的 C、MTB 偏好小的 C」有沒有重現？** **IPM 這半在 MNIST 上沒有重現**：IPM 的最佳 C 是 0.5–1，C 越大反而越差。MTB 偏好小 C（C=1）這半和原文一致。資料集不同（原文是 FEMNIST），報告時要註明。

### 11.3 第三位：Figure 4 跑 14 次、Table 5 跑 12 次，再做總對照表

**1. 更新程式、確認環境**

```bash
git checkout main && git pull
source ~/.venvs/dpbrem/bin/activate      # Windows：.venv\Scripts\activate
python sanity_check.py                    # 約 1 分鐘，應印出 7/7 checks passed
```

**2. 先量自己電腦的速度。** 跑第 3 節的短跑指令（T=100），所花時間乘以 10，大約就是單獨跑一次 T=1000 的時間。MTB δB=30% 會慢約 1.8 倍；Table 5 的 q<1 每輪只有 q×100 個 client，會比較快。

| 電腦 | 26 次大約要多久 |
|---|---|
| 第一位的 RTX 4050 Laptop，同時跑 3 個 | 3–3.5 小時 |
| 和第二位同等級的電腦（單獨跑一次要 50–60 分鐘），一次跑一個 | 22–26 小時，**來不及** |

如果算出來 12/21 晚上之前跑不完，**今天就在群組說**，討論要不要改由第一位的 4050 代跑。

**3. 開始跑**

```bash
python scripts/run_queue.py scripts/jobs_member3_1223.txt --dry-run   # 列出還沒跑的，現在應該是 26 個
python scripts/run_queue.py scripts/jobs_member3_1223.txt -j 3        # 同時跑 3 個；RAM 8 GB 用 -j 2
```

- 中斷後再執行同一條指令，已經完成的會自動跳過。
- **清單的順序就是優先順序**（12/20 已經重排）：
  1. Figure 4 的 ε=1 和 ε=∞，共 8 次。第 19 頁要的就是這兩欄。
  2. ε=8，6 次。
  3. Table 5，12 次。
- ε=∞ 的 DP-LFH 不用跑。σ=0 時 DP-LFH 和 DP-BREM 完全相同，`plot.py` 會自動沿用 DP-BREM 的值。
- 進度落後時的最低要求（負責人.md：同一方法、同一惡意比例、兩個 ε）**已經達成**：DP-BREM、δB=30% 的 ε=1 和 ε=3 都在 main 上。IPM 是 0.530 和 0.777，MTB 是 0.336 和 0.501。
- log 由 `run_queue.py` 以 UTF-8 寫到 `logs/`。不要再用 PowerShell 的 `>` 或 `Tee-Object` 另存一份，那樣會變成 UTF-16，GitHub 會顯示成二進位。

**4. 推上來**（開新分支，由第一位合併進 main）

```bash
git checkout -b member3-12/23
git add results/fig4 results/table5 logs
git commit -m "Member 3: Figure 4 and Table 5 runs (seed 1)"
git push -u origin member3-12/23
```

**5. 出圖出表**：`python scripts/plot.py`

- 產生 `results/figures/fig4_ours.png`、`fig4_compare.png`、`results/summary/table5.md` 和 `comparison_all.csv`。
- 最後幾行會列出還缺哪些點。三個分支都合併後應該是 0。

**總對照表（第 22 頁）**

- 來源是 `results/summary/comparison_all.csv`。欄位有 `figure, setting, x, paper, ours, diff, within_0.03, seeds, files`，其中 `within_0.03 = True` 就是「一致」。
- 指南要求每張圖表挑 2–3 點。以下是已經有數據的建議代表點，Figure 4 和 Table 5 等你跑完再補：

| 實驗 | 原文設定 | 我們的設定 | 原文結果 | 我們的結果 | 差距 | 建議結論 |
|---|---|---|---|---|---|---|
| Fig 3, DP-BREM, IPM, δB=30% | MNIST, ε=3 | 相同 | 0.75 | 0.777 | +0.027 | 一致 |
| Fig 3, DP-LFH, IPM, δB=10% | MNIST, ε=3 | 相同 | 0.10 | 0.253 | +0.153 | 趨勢一致（都崩潰，排名相同） |
| Fig 3, DP-BREM, MTB, δB=30% | MNIST, ε=3 | 相同 | 0.70 | 0.501 | −0.199 | 趨勢一致（仍高於 DP-FedSGD 的 0.381；第二位的電腦跑出 0.544） |
| Fig 5, DP-BREM, MTB, ε=1, δB=30%, R0=5 | MNIST | 相同 | 0.58 | 0.553 | −0.027 | 一致 |
| Fig 5, DP-BREM, IPM, ε=1, δB=30%, R0=15 | MNIST | 相同 | 0.15 | 0.189 | +0.039 | 趨勢一致（R0=15 都是最低） |
| Table 3, DP-BREM 比 Baseline 多的時間 | MNIST, Tesla P100 | MNIST, RTX 4050 Laptop | +7.9–16.3% | +7.7–13.8% | — | 一致（10.5 節） |
| Table 4, 最佳 C | FEMNIST, ε=4 | MNIST, ε=3 | 0.5–2 | 0.5–1 | — | 趨勢一致（資料集不同） |

**設定差異頁（第 23 頁）要列的項目**

- **第 7 節已確認的程式差異**：
  - 非 IID 切分：程式是 500 片、每人 5 片；論文是 400 片、每人 4 片。
  - 第一輪動量：程式是 m₁ = (1−β)g₁，論文是 m₁ = g₁。
  - DP-FedSGD 的 C 論文沒寫，我們用 1。
- **這次的範圍縮減**：
  - 方法 6 種只比 3 種，攻擊 4 種只用 2 種。
  - Table 4 原文是 FEMNIST、ε=4，Table 5 原文是 CIFAR-10、ε=2，我們都換成 MNIST、ε=3。
  - 每一點只跑 seed 1。
- **三個人的電腦不同**：
  - 時間不能互相比較。
  - 同一設定在不同電腦上，不穩定的點最多差 0.066（11.2）。
- **原文數值是從圖上讀的**，誤差約 ±0.02。兩個人獨立讀圖的結果相同。

### 11.4 Q&A 要更新的兩個回答

- **「只跑一個 seed，結果可靠嗎？」**（第一位回答）指南寫「同機器同 seed 完全相同」，這不完全正確。實測結果：
  - 同一台電腦：T=20 重跑完全相同；Demo 設定（T=100）的 final_acc 兩次都是 0.4391，但 50 個評估點中有 4 點差 0.0001。
  - 不同電腦：穩定的設定差距 ≤ 0.003，不穩定的設定（MTB δB=30%、已崩潰的 DP-LFH）最多差 0.066（11.2）。
- **「和原文差在哪？」**（第二、三位回答）除了指南列的切分方式、第一輪動量、GPU 浮點差異和讀圖誤差，可以補充：δB=30% 正好在 DP-BREM 能撐住的邊緣，所以對隨機性最敏感（11.2 的表）。

### 11.5 接下來三天

| 日期 | 第一位 | 第二位 | 第三位 |
|---|---|---|---|
| 12/20（日）晚上 | 把 `figure3-results` 合進 main | 開始做第 11–16 頁 | 量速度，開始跑 26 次 |
| 12/21（一） | 第 1–10 頁定稿，用 `./run.sh` 錄備用 Demo 影片 | 第 11–16 頁和講稿 | 跑完後推上來，`plot.py`，第 17–25 頁和講稿 |
| 12/22（二） | 確認報告用的電腦，彩排 | 彩排 | 合併三個人的投影片，彩排計時，跑指南的「交件前檢查清單」 |
| 12/23（三） | 報告 | 報告 | 報告 |

投影片格式照指南：
- 標題直接寫結論。
- 結果頁左邊是原文（Paper），右邊是我們（Ours），Y 軸範圍相同。`plot.py` 的圖 Y 軸固定是 0–1。
- 三種方法的顏色固定：DP-BREM 藍色圓點、DP-FedSGD 橘色方塊、DP-LFH 綠色三角形，`plot.py` 已經設定好。
- 每張圖的標題已經寫了資料集、ε、攻擊和 seed 數。

---
---

# （以下是作者原始 README）

# DP-BREM: Differentially-Private and Byzantine-Robust Federated Learning with Client Momentum
This is the code of our work [DP-BREM](https://arxiv.org/abs/2306.12608) [USENIX Security' 25]

## Two ways to run this code

1. Directly run `main.py` with the required parameters, see `get_args()` in `arg.py` for more details.
2. Use `set_args()` in `arg.py` to get the object args, then pass it into `train_one_run_and_write_to_file(args, filename)` in `train.py`. If you want to process multiple jobs, pass a list of args to `sequntial_train_and_write_file(args_list, filename_list).`
