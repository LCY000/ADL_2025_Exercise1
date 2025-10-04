# NTU ADL 2025 Fall - HW1

## 🎓 課程資訊
本專案為**台灣大學應用深度學習 (Applied Deep Learning) 課程**的第一次作業練習。

## ⚡ 快速開始

**如果你想直接執行作業，請使用 `hw1/` 目錄：**

```bash
cd hw1/
bash download.sh              # 下載預訓練模型
bash run.sh context.json test.json prediction.csv
```

**如果你想查看完整程式碼或進行開發，可以查看主目錄的檔案。**

## 📝 專案簡介
本作業實現一個**中文閱讀理解問答系統**，採用兩階段的深度學習模型架構：

1. **Stage 1: 段落選擇模型 (Multiple Choice Model)**
   - 輸入：問題 + 四個候選段落
   - 輸出：選出最相關的 Top-2 段落
   - 模型：基於 BERT 的多選題模型

2. **Stage 2: 問答模型 (Question Answering Model)**  
   - 輸入：問題 + Stage 1 選出的段落
   - 輸出：從段落中抽取答案
   - 模型：基於 BERT 的問答模型

## 🏗️ 專案結構
```
├── README.md                   # 專案說明文件（主要）
├── requirements.txt            # Python 依賴套件
├── run.sh                      # 主要執行腳本
├── predict.py                  # 整合推論程式（兩階段）
├── predict_stage1.py          # 段落選擇模型推論
├── predict_stage2.py          # 問答模型推論
├── utils_qa.py                # 問答模型工具函數
├── train_losses.json          # 訓練損失記錄
├── NTU ADL 2025 Fall - HW1.pdf # 作業說明文件
├── report_b11109005.docx      # 作業報告
├── dataset/                    # 資料集
│   ├── context.json           # 段落文本資料
│   ├── train.json             # 訓練資料
│   ├── valid.json             # 驗證資料
│   ├── test.json              # 測試資料
│   └── sample_submission.csv  # 提交格式範例
└── hw1/                       # 📁 完整作業目錄
    ├── README.md              # 作業專用說明文件
    ├── requirements.txt       # 作業依賴套件
    ├── download.sh            # 模型下載腳本
    ├── run.sh                 # 作業執行腳本
    ├── predict.py             # 作業推論程式
    ├── predict_test_onlyQA.py # 純 QA 測試程式
    ├── utils_qa.py            # QA 工具函數
    ├── adl-hw1-model1.ipynb   # 段落選擇模型訓練筆記本
    ├── adl-hw1-model2.ipynb   # 問答模型訓練筆記本
    └── report_b11109005.pdf   # 作業報告 PDF
```

## 📌 重要說明

### 兩種使用方式

**方式一：使用完整作業目錄（推薦）**
```bash
cd hw1/
bash download.sh              # 下載預訓練模型
bash run.sh context.json test.json prediction.csv
```

**方式二：使用主目錄（需自行準備模型）**
```bash
# 主目錄沒有包含模型檔案
bash run.sh dataset/context.json dataset/test.json prediction.csv
```

## 🔧 環境設置

### 系統需求
- Python 3.10+
- CUDA 支援的 GPU（建議）

### 安裝依賴
```bash
pip install -r requirements.txt
```

### 主要依賴套件
- `torch==2.1.0` - PyTorch 深度學習框架
- `transformers==4.50.0` - Hugging Face Transformers
- `datasets==2.21.0` - 資料集處理
- `accelerate==0.34.2` - 訓練加速
- `scikit-learn==1.5.1` - 機器學習工具
- `pandas` - 資料處理
- `numpy==1.26.4` - 數值計算

## 🚀 使用方法

### 快速開始（推薦使用 hw1/ 目錄）

**完整作業流程**：
```bash
# 1. 進入作業目錄
cd hw1/

# 2. 下載預訓練模型
bash download.sh

# 3. 執行推論
bash run.sh context.json test.json prediction.csv
```

### 進階使用

**在主目錄執行（需自行準備模型）**：
```bash
# 主目錄執行（需要預先訓練或下載模型）
bash run.sh dataset/context.json dataset/test.json prediction.csv
```

**分階段執行**：
```bash
# 僅執行段落選擇（Stage 1）
python predict_stage1.py dataset/context.json dataset/test.json stage1_output.json

# 僅執行問答（Stage 2）
python predict_stage2.py dataset/context.json stage1_output.json final_output.csv
```

### 參數說明
- `context.json`: 包含所有候選段落的文件
- `test.json`: 測試問題文件
- `prediction.csv`: 最終預測結果輸出文件

## 📊 資料格式

### 輸入格式
**context.json**:
```json
[
  "段落文本1...",
  "段落文本2...",
  ...
]
```

**test.json**:
```json
[
  {
    "id": "問題ID",
    "question": "問題文本",
    "paragraphs": [段落索引1, 段落索引2, 段落索引3, 段落索引4]
  },
  ...
]
```

### 輸出格式
**prediction.csv**:
```csv
id,answer
問題ID1,答案1
問題ID2,答案2
...
```

## 🤖 模型架構

### Stage 1: 段落選擇模型
- **基礎模型**: 
  - `model_1`: `bert-base-chinese`
  - `model_1_2`, `model_1_3`: `hfl/chinese-roberta-wwm-ext-large`
- **任務類型**: 多選題分類
- **輸入**: `[CLS] 問題 [SEP] 段落 [SEP]`
- **輸出**: 每個段落的相關性分數
- **選擇策略**: 選取分數最高的 Top-2 段落

### Stage 2: 問答模型  
- **基礎模型**: 
  - `model_2`: `bert-base-chinese`
  - `model_2_2`, `model_2_4`: `hfl/chinese-roberta-wwm-ext-large`
- **任務類型**: 抽取式問答
- **輸入**: `[CLS] 問題 [SEP] 段落 [SEP]`
- **輸出**: 答案的起始和結束位置
- **後處理**: 使用 n-best 預測結合兩個段落的結果

### 模型比較
- **BERT-base-chinese**: 12 層 Transformer，110M 參數，基礎中文預訓練模型
- **Chinese-RoBERTa-wwm-ext-large**: 24 層 Transformer，324M 參數，使用全詞遮蔽 (Whole Word Masking) 和擴展訓練資料的大型中文模型，在多項中文 NLP 任務上表現優異

## 📈 模型訓練

訓練過程使用 Jupyter Notebook 實現：
- `hw1/adl-hw1-model1.ipynb`: 段落選擇模型訓練
- `hw1/adl-hw1-model2.ipynb`: 問答模型訓練

訓練參數和結果記錄在各自的輸出目錄中。

## 📋 實驗結果

訓練損失曲線和驗證指標保存在：
- `train_losses.json`: 總體訓練損失
- `model_*/train_losses.json`: 各模型訓練損失
- `model_*/val_losses.json`: 驗證損失
- `model_*/val_em_scores.json`: 驗證完全匹配分數

## 🔍 注意事項

1. **模型檔案**: 訓練好的模型保存在 `model_1*/` 和 `model_2*/` 目錄中（因檔案過大未上傳至 GitHub）
2. **GPU 記憶體**: 推論時建議使用 GPU 以獲得更快的速度
3. **中文處理**: 使用 `bert-base-chinese` 和 `hfl/chinese-roberta-wwm-ext-large` 模型處理中文文本
4. **批次處理**: 程式支援批次處理多個問題

### 模型檔案說明
由於模型檔案過大（總計約 5.5GB），這些檔案未包含在 GitHub 倉庫的主目錄中：

**主目錄狀態**：
- ❌ 不包含預訓練模型檔案
- ✅ 包含完整的訓練和推論程式碼
- ✅ 包含資料集和配置檔案

**hw1/ 目錄狀態**：
- ✅ 包含完整的作業提交檔案
- ✅ 包含模型下載腳本 (`download.sh`)
- ✅ 可透過 Google Drive 下載預訓練模型
- ✅ 包含專用的 `requirements.txt` 和 `run.sh`

**建議使用流程**：
1. 優先使用 `hw1/` 目錄進行完整作業執行
2. 使用 `hw1/download.sh` 自動下載預訓練模型
3. 主目錄適合進行程式碼開發和模型訓練

## 📚 參考資料

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [SQuAD: Stanford Question Answering Dataset](https://rajpurkar.github.io/SQuAD-explorer/)

## 👨‍💻 作者資訊

- **學號**: B11109005
- **課程**: NTU Applied Deep Learning 2025 Fall
- **作業**: Homework 1 - Reading Comprehension

---

*本專案為學術作業，僅供學習參考使用。*