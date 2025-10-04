#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
predict_stage2.py
-----------------
流程：
1. 讀取 model_1 的 predictions.json (段落選擇結果)
2. 結合 test.json + context.json，產生 QA 格式輸入
3. 使用 model_2 (QA 模型) 做推論
4. 輸出最終答案 final_predictions.json
"""

import argparse
import json
import torch
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from utils_qa import postprocess_qa_predictions
from tqdm import tqdm   # ✅ 加上進度條

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="第二階段 QA 模型路徑")
    parser.add_argument("--predictions", type=str, default="predictions.json", help="第一階段輸出")
    parser.add_argument("--test_file", type=str, default="dataset/test.json")
    parser.add_argument("--context_file", type=str, default="dataset/context.json")
    parser.add_argument("--output_file", type=str, default="final_predictions.json")
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--doc_stride", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=4)  # ✅ 改小，避免 MPS 記憶體爆掉
    return parser.parse_args()

def prepare_stage2_dataset(predictions_path, test_path, context_path):
    """根據第一模型的輸出，選定段落並組成 QA 格式"""
    with open(predictions_path, "r", encoding="utf-8") as f:
        preds = {item["id"]: item["prediction"] for item in json.load(f)}

    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    with open(context_path, "r", encoding="utf-8") as f:
        context = json.load(f)

    squad_data = []
    for example in test_data:
        qid = example["id"]
        question = example["question"]
        pred_idx = preds[qid]  # 第一模型選出的 index
        para_id = example["paragraphs"][pred_idx]
        context_text = context[para_id]

        squad_data.append({
            "id": qid,
            "context": context_text,
            "question": question,
            "answers": {"text": [], "answer_start": []}  # 推論階段不需要答案
        })

    return Dataset.from_list(squad_data)

def main():
    args = parse_args()

    # ✅ 自動偵測裝置
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("🚀 使用裝置:", device)

    # 載入模型
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_path)
    model.to(device)  # ✅ 移到裝置
    model.eval()

    # 準備 dataset
    dataset = prepare_stage2_dataset(args.predictions, args.test_file, args.context_file)

    # tokenize
    def prepare_features(examples):
        tokenized_examples = tokenizer(
            examples["question"],
            examples["context"],
            truncation="only_second",
            max_length=args.max_seq_length,
            stride=args.doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )

        # 建立 example_id 對應
        sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")
        tokenized_examples["example_id"] = []

        for i in range(len(tokenized_examples["input_ids"])):
            sample_index = sample_mapping[i]
            tokenized_examples["example_id"].append(examples["id"][sample_index])

        return tokenized_examples

    features = dataset.map(prepare_features, 
                           batched=True,
                           remove_columns=dataset.column_names)

    # dataloader
    from torch.utils.data import DataLoader
    def collate_fn(batch):
        return {
            "input_ids": torch.tensor([f["input_ids"] for f in batch]),
            "attention_mask": torch.tensor([f["attention_mask"] for f in batch]),
            "token_type_ids": torch.tensor([f["token_type_ids"] for f in batch]) if "token_type_ids" in batch[0] else None,
        }
    dataloader = DataLoader(features, batch_size=args.batch_size, collate_fn=collate_fn)

    # 推論 + 進度條
    all_start_logits, all_end_logits = [], []
    for batch in tqdm(dataloader, desc="Running inference"):
        # ✅ 把 batch 丟到裝置
        batch = {k: v.to(device) for k, v in batch.items() if v is not None}
        with torch.no_grad():
            outputs = model(**batch)
            all_start_logits.append(outputs.start_logits.cpu().numpy())
            all_end_logits.append(outputs.end_logits.cpu().numpy())

    start_logits = np.concatenate(all_start_logits, axis=0)
    end_logits = np.concatenate(all_end_logits, axis=0)

    # 後處理
    predictions = postprocess_qa_predictions(
        examples=dataset,
        features=features,
        predictions=(start_logits, end_logits),
        n_best_size=20,
        max_answer_length=30,
        output_dir=None,
    )

    # 輸出csv結果
    df = pd.DataFrame(list(predictions.items()), columns=["id", "answer"])
    df.to_csv(args.output_file, index=False, encoding="utf-8")
    print(f"✅ 已完成第二階段推論，結果存在 {args.output_file}")

if __name__ == "__main__":
    main()
