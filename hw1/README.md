# ADL HW1 - 微調模型並進行預測

學號：b11109005  

---

## 📌 環境需求
- Python 3.10
- 依賴套件請見 `requirements.txt`

## 📌 檔案說明
```
.
├── README.md                   # 本文件
├── requirements.txt            # 需要的套件
├── download.sh                 # 下載並解壓模型
├── run.sh                      # 主程式入口，執行推論
├── predict.py                  # 整合兩階段推論 (段落選擇 + QA)
├── report.pdf                  # 作業報告
├── adl-hw1-model1.ipynb        # Multiple Choice 模型訓練程式
├── adl-hw1-model2.ipynb        # QA 模型訓練程式
```

## 📌 測試 / 推論流程
1. 先下載模型
```
bash download.sh
```
2. 執行推論
```
bash run.sh "context.json 位置" "test.json 測試檔位置" "輸出位置"
```

## 📌 輸出格式

最終輸出為 prediction.csv，格式如下：
```
id,answer
11,愛因斯坦
22,台北市
...
```

## 📌 注意事項
- download.sh 會自動下載並解壓縮兩個模型到 ./model1 和 ./model2。
- run.sh 會呼叫 predict.py，先用段落選擇模型挑出相關段落，再用 QA 模型預測答案。
