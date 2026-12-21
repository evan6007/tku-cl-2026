# 2026 持續學習 課堂筆記本（Colab）

| 週次 | 主題 | Notebook | 資料 |
|---|---|---|---|
| 第 10 週 | CH-HNN 輸入相依神經元門控 | [在 Colab 開啟](https://colab.research.google.com/github/evan6007/tku-cl-2026/blob/main/week10/Week10_CHHNN.ipynb) | `week10/cl10_*.npz`（Notebook 第一格會自動下載） |
| 第 11 週 | SemaSNNCL 線上原型路由 | [在 Colab 開啟](https://colab.research.google.com/github/evan6007/tku-cl-2026/blob/main/week11/Week11_SemaSNNCL.ipynb) | 沿用 `week10/cl10_*.npz`（Notebook 第一格會自動下載） |
| 第 12 週 | 增量偵測（偽標籤） | [在 Colab 開啟](https://colab.research.google.com/github/evan6007/tku-cl-2026/blob/main/week12/Week12_IncDet.ipynb) | `week12/cl12_train.zip`、`cl12_valtest.zip`、`old_model.pt`（Notebook 第一格會自動下載） |
| 第 13 週 | 強化學習入門：DQN 貪食蛇 | [在 Colab 開啟](https://colab.research.google.com/github/evan6007/tku-cl-2026/blob/main/week13/Week13_RL_Snake.ipynb) | `week13/snake_env.py`（Notebook 第一格會自動下載）；`viewer.html` 是測試台：下載後雙擊開，把 policy.csv 拖進去 |
| 第 14 週 | 學會夜晚，別忘了白天：回放＋蒸餾 | [在 Colab 開啟](https://colab.research.google.com/github/evan6007/tku-cl-2026/blob/main/week14/Week14_RL_Snake_DayNight.ipynb) | `week14/snake_env.py`、`day_policy.csv`（上週的白天蛇，Notebook 第一格會自動下載）；`viewer.html` 測試台可切換白天、夜晚 |
| 第 14 週加碼 | 自己寫 PPO、SAC：長腿賽跑（往前跑、倒退跑、蒸餾） | [在 Colab 開啟](https://colab.research.google.com/github/evan6007/tku-cl-2026/blob/main/week14/Week14_PPO_SAC_Runner.ipynb) | `week14/runner_env.py`（Notebook 第一格會自動下載） |

資料：CIFAR-10 影像經 ImageNet 預訓練 MobileNetV3-Small 抽出的 576 維特徵；測試檔不含答案。
