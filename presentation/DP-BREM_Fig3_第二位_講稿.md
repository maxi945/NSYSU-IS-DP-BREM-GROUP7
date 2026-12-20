# DP-BREM Figure 3（MNIST／IPM）第二位逐字講稿

12/9 第二次報告，目標 8 分鐘。

## 第 1 頁　Figure 3 Robustness Evaluation

【建議時間】0:00–0:50（約 50 秒）

大家好，我是第二位報告者。第一位組員已經跑通作者程式、建立共用環境，也完成 MNIST 上 DP-BREM 無攻擊的基準。

我是在這個共用版本上延伸，沒有另外重寫程式，演算法也沒有更動。我負責論文 Figure 3 中 MNIST 搭配 IPM 攻擊的魯棒性比較。

接下來依序說明研究問題、三種方法的實作差異、參數設定、自動化流程，最後是進度和初步結果。

## 第 2 頁　Research Question

【建議時間】0:50–2:00（約 70 秒）

這篇論文的場景是 Federated Learning，聯邦學習：Client 不上傳原始資料，只把模型更新交給 Server 聚合。其中可能有 Byzantine Client，也就是故意回傳有害更新的惡意節點。

Figure 3 逐步提高惡意 Client 的比例，要回答：DP-BREM 能不能在 Differential Privacy，也就是差分隱私的條件下，維持較好的 Byzantine Robustness，也就是遇到惡意更新仍維持效能的能力。

我們的範圍是 MNIST 搭配 IPM 攻擊。IPM 是 Inner-Product Manipulation，惡意 Client 會送出和正常更新反方向的更新。三種方法乘上 K 等於 0、20、30，共九組實驗，只是 Figure 3 的一個子圖。

## 第 3 頁　Method Comparison

【建議時間】2:00–3:20（約 80 秒）

三種方法用同一份程式，差別只在三個參數：privacy-type、client-clip-type 和 beta。

DP-BREM 用 CDP，也就是由 Server 提供隱私。Client 保留部分過去的更新方向，也就是 Momentum，β 等於 0.9；Server 先做 Center Clipping，限制每個 Client 偏離中心的程度，聚合後才加 Noise。

DP-LFH 同樣有 Momentum 和 Center Clipping，但用 LDP，Noise 在 Client 本地就加入。

DP-FedSGD 不用 Momentum，改用 Direct Clipping 直接限制更新大小，再由 Server 加 Noise。

所以重點是兩件事：Noise 加在哪裡，以及有沒有 Momentum 搭配 Center Clipping。

## 第 4 頁　Experimental Parameters

【建議時間】3:20–4:20（約 60 秒）

我們只讓兩個變數改變：方法，和 Byzantine Client 數 K。其他條件依論文 Appendix E 固定：MNIST、100 個 Client、1000 輪、Seed 1、每輪全部 Client 參與、資料抽樣率 0.05、Learning Rate 從 0.1 線性降到 0.01。

Noise Multiplier σ 是 0.06，依 Theorem 1 換算，ε 約等於 3。R 是 10、C 是 1，程式中兩者都會線性降到 0.3 倍。

要注意兩點：程式預設 C 是 5、β 是 0，和論文不同，所以指令一律明確寫出；論文沒給 DP-FedSGD 的 C，我們統一用 1。

## 第 5 頁　Automated Pipeline

【建議時間】4:20–5:30（約 70 秒）

執行只要一行指令，跑 PowerShell 腳本 run-fig3-local.ps1。

流程是：先確認 PyTorch、torchvision、Opacus 能載入，讀入實驗清單。每組開始前檢查對應的 .p 結果檔；已存在就跳過，不存在才執行 1000 輪。訓練時用 Tee-Object 同時顯示進度並寫入完整 Log；結束後保存 Pickle 原始結果，再由 summarize-fig3.py 算 Final Accuracy，輸出 CSV 和比較圖。

清單實際是八組，DP-BREM 無攻擊直接沿用第一位的結果。

好處是中途停掉不必重跑已完成的組；限制是沒有每輪的 checkpoint，某組跑到一半中斷，就得從頭開始。

## 第 6 頁　Current Progress

【建議時間】5:30–6:30（約 60 秒）

九組正式實驗已全部完成，每組都是完整 1000 輪。

依 Log 記錄，我在 Windows 上跑的八組，每組約 48 到 60 分鐘。DP-BREM 無攻擊是第一位在他的電腦上跑的，約 16 分鐘，硬體不同，不能直接比較。

產出有九個 Pickle 結果檔、九份完整 Log、comparison.csv、comparison.png，README 也補上環境、指令和結果說明，方便第三位接手。

環境是 repository 內的 .venv，PyTorch 2.7.1 搭配 CUDA 12.8、Opacus 1.6.0，程式輸出 device: cuda，確認有用 GPU；GPU 型號會再補確認。

## 第 7 頁　Preliminary Results

【建議時間】6:30–7:20（約 50 秒）

先說明 Final Accuracy：程式只在 50 個時間點測試，我們依論文取 t 大於等於 0.9T 的五個點，也就是第 917 到 999 輪這五點的平均，不是最後 100 輪逐輪平均。

初步看到四個現象：無攻擊時三種方法都在 93% 以上，訓練正常；K 增加時三者都下降；K 等於 20 和 30 時，DP-BREM 都最高，分別是 87.17% 和 77.73%；DP-LFH 下降最明顯，K 等於 20 時只剩 12.70%。

排名和整體趨勢初步與論文一致，逐點差距留到下次。

## 第 8 頁　Expected Outcomes

【建議時間】7:20–8:00（約 40 秒）

12/23 會完成這次保留的部分：計算下降幅度、和論文估讀值逐點比較、分析 Seed 與資料分割等差距來源、討論 Privacy 與 Robustness 的取捨，並和第三位的 Figure 4 整合。

目前限制是只有 Seed 1、沒有誤差範圍，原文數值是圖上估讀，範圍也只有 MNIST 和 IPM，所以只能說初步趨勢一致。接下來交給第三位。
