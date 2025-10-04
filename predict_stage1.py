#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
predict_1.py
----------
讀取已訓練好的 Multiple Choice 模型 (model_1/ps_model)，
對 dataset/test.json 做推論，並輸出 predictions.json。

流程：
1. 載入模型和 tokenizer
2. 讀取測試資料，結合 context.json，轉換成可用格式
3. 使用和訓練時一致的 preprocess_function 做 tokenization
4. 使用 Trainer.predict() 進行推論
5. 將預測結果存成 predictions.json
"""

import json
from itertools import chain
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForMultipleChoice, Trainer
import torch




# =============================
# Step 1: 載入 tokenizer 和模型
# =============================
model_path = "model_1/model_mc"  # 你訓練完存的 checkpoint 資料夾
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForMultipleChoice.from_pretrained(model_path)

# ✅ 自動偵測裝置
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print("🚀 使用裝置:", device)

model.to(device)  # 把模型搬到指定裝置

# =============================
# Step 2: 測試資料讀取與轉換
# =============================
def load_and_convert_test(file_path, context_path):
    """
    將 test.json 轉換成 Multiple Choice 格式的 Dataset
    （沒有 label，因為要做推論）
    - file_path: 測試檔路徑 (dataset/test.json)
    - context_path: 段落對照表 (dataset/context.json)
    """
    # 讀 test.json (格式: {"id", "question", "paragraphs": ["p1","p2","p3","p4"]})
    with open(file_path) as f:
        raw_data = json.load(f)
    dataset = Dataset.from_list(raw_data)

    # 讀 context.json (格式: {"p1": "段落文字1", "p2": "段落文字2", ...})
    with open(context_path) as f:
        context = json.load(f)

    # 將 paragraph IDs 轉換成實際文字
    def convert_to_mc(example):
        paragraphs = [context[pid] for pid in example["paragraphs"]]
        return {
            "id": example["id"],
            "question": example["question"],
            "paragraph0": paragraphs[0],
            "paragraph1": paragraphs[1],
            "paragraph2": paragraphs[2],
            "paragraph3": paragraphs[3],
        }

    return dataset.map(convert_to_mc)


test_dataset = load_and_convert_test("dataset/test.json", "dataset/context.json")


# =============================
# Step 3: Tokenizer 前處理
# =============================
def preprocess_function(examples):
    """
    將資料轉換成 Multiple Choice 格式可餵給模型
    - 每個 question 對應四個選項 (paragraph0~3)
    - 使用 tokenizer 做編碼，並還原成 (batch_size, num_choices, seq_len)
    """
    # 每個問題複製四次
    first_sentences = [[q] * 4 for q in examples["question"]]

    # 每題的四個候選段落
    second_sentences = [
        [examples["paragraph0"][i], examples["paragraph1"][i], examples["paragraph2"][i], examples["paragraph3"][i]]
        for i in range(len(examples["question"]))
    ]

    # 扁平化 (展平成一長串，再交給 tokenizer)
    first_sentences = list(chain(*first_sentences))
    second_sentences = list(chain(*second_sentences))

    # Tokenize (保持與訓練一致: max_length=512, padding="max_length")
    tokenized_examples = tokenizer(
        first_sentences,
        second_sentences,
        truncation=True,
        padding="max_length",
        max_length=512
    )

    # 還原成 (batch_size, 4, seq_len)
    result = {k: [v[i:i+4] for i in range(0, len(v), 4)] for k, v in tokenized_examples.items()}

    # 保留 id 方便對應結果
    result["id"] = examples["id"]
    return result


# 把前處理套用到測試集
tokenized_test = test_dataset.map(preprocess_function, batched=True)


# =============================
# Step 4: 推論
# =============================
trainer = Trainer(model=model, tokenizer=tokenizer)

# Trainer 會自動處理 DataLoader 和批次推論
predictions = trainer.predict(tokenized_test)

# 取最大機率的選項 (logits shape: [num_examples, num_choices])
preds = predictions.predictions.argmax(axis=1)


# =============================
# Step 5: 輸出結果
# =============================
results = []
for item, pred in zip(test_dataset, preds):
    results.append({"id": item["id"], "prediction": int(pred)})

with open("predictions.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("✅ 已完成推論，結果存在 predictions.json")
