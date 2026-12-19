# 原文數值（paper values）

論文：Gu, Li, Xiong, *DP-BREM*, USENIX Security '25。數值抄自 Group 7 的〈12/23 第三次報告指南〉，並和論文 PDF 核對過。
`scripts/plot.py` 讀這些檔案畫「原文」的虛線，並算出「我們 − 原文」的差距。

| 檔案 | 來源 | 設定 | 精度 |
|---|---|---|---|
| `fig3.csv` | Figure 3 MNIST 子圖（IPM、MTB） | ε=3，x 軸 δB = 0/10/20/30% | 從圖上目測，約 ±0.02 |
| `fig4.csv` | Figure 4 MNIST 子圖（IPM、MTB） | δB=30%，x 軸 ε = 1/3/8/inf | 從圖上目測，約 ±0.02 |
| `fig5.csv` | Figure 5（MNIST，DP-BREM） | ε ∈ {1,3} × δB ∈ {20,30}%，x 軸 R0 = 3/5/10/15 | 從圖上目測，約 ±0.02 |
| `table3.csv` | Table 3（MNIST，NVIDIA Tesla P100） | 每輪每個 client 的 ms | 表格原值 |
| `table4.csv` | Table 4（**FEMNIST**，ε=4） | 變動 C | 表格原值；我們在 MNIST 上做，只比較趨勢 |
| `table5.csv` | Table 5（**CIFAR-10**，ε=2，MTB） | 變動 q | 表格原值；我們在 MNIST 上做，只比較趨勢 |

原文自己的不一致：Figure 5 的 IPM、ε=1、δB=30%、R0=10 約 0.39，但 Figure 4 同一個設定約 0.55。
