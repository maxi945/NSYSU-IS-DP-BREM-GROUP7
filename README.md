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

<!--STATUS-->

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

<!--RESULTS-->

### 10.5 Table 3：執行時間

<!--TABLE3-->

### 10.6 工具怎麼用

```bash
source ~/.venvs/dpbrem/bin/activate        # 或 source .venv/bin/activate
python scripts/run_queue.py scripts/jobs_member1_1223.txt -j 3   # 排隊跑；log 寫到 logs/<資料夾>_<名稱>.log
python scripts/plot.py                                          # 出圖出表，最後列出還缺哪些點
python scripts/bench_table3.py                                  # Table 3，約 35 分鐘，跑的時候不要開其他實驗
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

<!--TIMING-->

### 10.8 Demo 腳本（第一位，2 分 30 秒）

設定：DP-BREM、IPM、K=20、ε=3、T=100（約 2 分鐘）。

```bash
source ~/.venvs/dpbrem/bin/activate
cd NSYSU-IS-DP-BREM-GROUP7
# 0:00 貼上這條並執行
python main.py -D mnist --aggregate-method average --privacy-type cdp -sigma 0.06 -R 10 \
  --client-clip-type center_clip -C 1 -beta 0.9 --attack-type ipm -K 20 -T 100 --seed 1 \
  --show-iter-acc --filename results/demo/dpbrem_ipm_K20_eps3_T100_seed1.p
# 1:20 訓練結束後
python read_result.py results/demo/dpbrem_ipm_K20_eps3_T100_seed1.p --no-curve
# 1:50 時間夠就現場跑（約 1 分鐘），不夠就用截圖
python sanity_check.py
# 最後打開 results/figures/fig3_compare.png（或 fig3_ours.png）
```

<!--DEMO-->

### 10.9 DP-BREM⁺（投影片第 9–10 頁）

![DP-BREM+ three-phase protocol](docs/dpbrem_plus_flow.png)

- **為什麼要 DP-BREM⁺**：DP-BREM 假設伺服器可信，伺服器會看到每個 client 的動量。DP-BREM⁺ 假設伺服器在隱私上是惡意的，client 也有少數是惡意的，但它算出來的仍然是 Eq.(12) 的 Σ Clip_C(m̄ᵢ − m̃ₜ₋₁) + N(0, R²σ²I)，所以隱私和魯棒性保證都和 DP-BREM 一樣。
- **Phase 1 安全輸入驗證（EIFFeL）**：client 把 zᵢ = Clip_C(m̄ᵢ − m̃ₜ₋₁) 和「zᵢ 合法」的證明用 Shamir 秘密分享分給其他 client；其他 client 在分享值上算出證明摘要交給伺服器；伺服器重建摘要並檢查 Valid(zᵢ) = (‖zᵢ‖ ≤ C)，得到合法輸入集合 I_Valid。伺服器全程看不到 zᵢ 本身。
- **Phase 2 安全噪音產生**：每個 client 產生 l 個隨機位元並分享出去，全部 XOR 起來就是一個 [0,1] 均勻亂數的二進位小數；再用 MPC 做 Box–Muller 轉換，a = √(−2 ln u)·cos 2πv、b = √(−2 ln u)·sin 2πv，乘上 Rσ。最後每個 client 拿到的只是高斯噪音 ξ 的一份分享值，沒有人知道或能控制 ξ。
- **Phase 3 合併**：因為 Shamir 分享是線性的，每個 client 在本地把合法輸入的分享值和噪音的分享值加起來交給伺服器，伺服器只重建出 Σ zᵢ + ξ。
- **複雜度**（原文 Sec. 5.2）：有輸入驗證的安全聚合每個 client O(mnd)、伺服器 O(n² + md·min{n, m²})；安全噪音產生全部 client 合計 O(mnd)。n 是 client 數，m 是惡意 client 數，d 是模型維度。
- **為什麼原文沒有另外做實驗**：DP-BREM⁺ 算出的聚合值和噪音分布都和 DP-BREM 相同，訓練出的模型分布一樣，所以準確率就是 DP-BREM 的結果；差別只在密碼協定的成本。


---
---

# （以下是作者原始 README）

# DP-BREM: Differentially-Private and Byzantine-Robust Federated Learning with Client Momentum
This is the code of our work [DP-BREM](https://arxiv.org/abs/2306.12608) [USENIX Security' 25]

## Two ways to run this code

1. Directly run `main.py` with the required parameters, see `get_args()` in `arg.py` for more details.
2. Use `set_args()` in `arg.py` to get the object args, then pass it into `train_one_run_and_write_to_file(args, filename)` in `train.py`. If you want to process multiple jobs, pass a list of args to `sequntial_train_and_write_file(args_list, filename_list).`
