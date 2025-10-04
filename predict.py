#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
predict.py
----------
整合兩階段推論：
1. Stage 1: Multiple Choice 模型，從四個段落選出最相關的一段（此版本改為「選 Top-2」）  
2. Stage 2: QA 模型，根據 Stage1 的 Top-2 段落各自預測答案，最後用 nbest 分數決勝      
最終輸出 CSV 檔 (prediction.csv)，符合助教評測格式
"""

import sys
import os
import json
import torch
import numpy as np
import pandas as pd
from itertools import chain
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForMultipleChoice,
    AutoModelForQuestionAnswering,
    Trainer
)
from torch.utils.data import DataLoader
from utils_qa import postprocess_qa_predictions
from tqdm import tqdm


# =============================
# Stage 1: 段落選擇 (Multiple Choice)
# =============================
def run_stage1(context_path, test_path, model_path="./model1/model_mc"):
    """
    使用 Multiple Choice 模型選段落
    輸出: dict[id] = [top1_idx, top2_idx]  （由高到低）                          
    """

    print("\n==============================")
    print(" [Stage 1] 段落選擇開始")
    print("==============================")

    # 載入 tokenizer & 模型
    print("👉 載入 Stage1 模型與 tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForMultipleChoice.from_pretrained(model_path)

    # ✅ 自動偵測裝置
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"🚀 [Stage1] 使用裝置: {device}")
    model.to(device)

    # 讀取測試檔
    print("👉 載入測試資料與 context.json ...")
    with open(test_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    dataset = Dataset.from_list(raw_data)

    with open(context_path, "r", encoding="utf-8") as f:
        context = json.load(f)

    # 把 paragraph id 轉成實際文字
    print("👉 轉換測試資料格式 (段落 ID -> 文字)")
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

    dataset = dataset.map(convert_to_mc)

    # tokenizer 前處理
    print("👉 對測試資料進行 tokenizer 編碼 ...")
    def preprocess_function(examples):
        # 每個 question 複製 4 次，對應四個段落
        first_sentences = [[q] * 4 for q in examples["question"]]
        # 四個候選段落
        second_sentences = [
            [examples["paragraph0"][i], examples["paragraph1"][i],
             examples["paragraph2"][i], examples["paragraph3"][i]]
            for i in range(len(examples["question"]))
        ]
        # 攤平成一長串
        first_sentences = list(chain(*first_sentences))
        second_sentences = list(chain(*second_sentences))
        # tokenization
        tokenized = tokenizer(
            first_sentences, second_sentences,
            truncation=True, padding="max_length", max_length=512
        )
        # 還原成 (batch_size, 4, seq_len)
        result = {k: [v[i:i+4] for i in range(0, len(v), 4)]
                  for k, v in tokenized.items()}
        result["id"] = examples["id"]
        return result

    tokenized = dataset.map(preprocess_function, batched=True)

    # 建立 Trainer 並推論
    print("👉 開始 Stage1 推論 (選段落 Top-2) ...")  # [CHANGED]
    trainer = Trainer(model=model, processing_class=tokenizer)
    predictions = trainer.predict(tokenized)
    logits = predictions.predictions  # 形狀約為 [num_examples, 4]

    # 由每題四個分數中取 Top-2（由高到低） [NEW]
    top2_indices = np.argsort(logits, axis=1)[:, -2:][:, ::-1]  # shape [N, 2]

    print("✅ Stage1 完成: 已選出每題的 Top-2 段落\n")
    # 回傳 {qid: [top1_idx, top2_idx]}
    return {ex["id"]: list(map(int, top2))
            for ex, top2 in zip(dataset, top2_indices)}


# =============================
# Stage 2: QA 預測（對 Top-2 各跑一次，用 nbest 分數決勝）  # [CHANGED]
# =============================
def run_stage2(stage1_top2, context_path, test_path,
               model_path="./model2/model_qa",
               output_file="prediction.csv"):
    """
    使用 QA 模型做最終答案推論（Top-2 融合）
    流程：
      1) 展平成「每題兩個候選段落」的 QA examples（id: qid__cand{0|1}）         # [NEW]
      2) 一次性 tokenize + 推論
      3) 用 utils_qa.postprocess_qa_predictions 產生 nbest
      4) 每題比較 cand0 與 cand1 的 nbest[0]["score"]，分數高者的 text 為最終答案
    輸出: prediction.csv
    """

    print("\n==============================")
    print(" [Stage 2] QA 預測開始（Top-2 融合）")
    print("==============================")

    # ✅ 自動偵測裝置
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"🚀 [Stage2] 使用裝置: {device}")

    # 載入 tokenizer & 模型
    print("👉 載入 Stage2 模型與 tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_path)
    model.to(device)
    model.eval()

    # 讀資料
    print("👉 載入 test.json 與 context.json ...")
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    with open(context_path, "r", encoding="utf-8") as f:
        context = json.load(f)

    # === 根據 Stage1 Top-2，展平成「每題兩個候選」的 QA examples（SQuAD 格式） ===  # [NEW]
    print("👉 根據 Stage1 Top-2，建立展平後的 QA 格式資料 ...")
    flat_examples = []
    for example in test_data:
        qid = example["id"]
        question = example["question"]
        pids = example["paragraphs"]
        top2 = stage1_top2[qid]  # [top1_idx, top2_idx]
        for rank, idx in enumerate(top2):
            para_id = pids[idx]
            context_text = context[para_id]
            flat_examples.append({
                "id": f"{qid}__cand{rank}",         # 確保全域唯一 id
                "context": context_text,
                "question": question,
                "answers": {"text": [], "answer_start": []}  # 測試集無標答
            })

    raw_dataset = Dataset.from_list(flat_examples)  # examples 給 postprocess 用

    # === tokenizer & features（含 offset 遮罩與較大的 doc_stride） ===      
    print("👉 對 QA 資料進行 tokenizer 編碼（含 offset 遮罩） ...")
    max_length = 512
    doc_stride = 196        

    def prepare_features(examples):
        tokenized_examples = tokenizer(
            examples["question"],
            examples["context"],
            truncation="only_second",
            max_length=max_length,
            stride=doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )

        # —— 只保留 context 的 offsets，其他（question/special）設成 None ——      # [NEW]
        if "offset_mapping" in tokenized_examples:
            offset_mapping = tokenized_examples["offset_mapping"]
            for i in range(len(offset_mapping)):
                try:
                    sequence_ids = tokenized_examples.sequence_ids(i)  # fast tokenizer
                except AttributeError:
                    sequence_ids = tokenized_examples.encodings[i].sequence_ids
                offset_mapping[i] = [
                    (o if sequence_ids[k] == 1 else None)
                    for k, o in enumerate(offset_mapping[i])
                ]

        # 建立 example_id 對應，供 postprocess 還原到 example
        sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")
        example_ids = []
        for i in range(len(tokenized_examples["input_ids"])):
            sample_index = sample_mapping[i]
            example_ids.append(examples["id"][sample_index])
        tokenized_examples["example_id"] = example_ids
        return tokenized_examples

    features = raw_dataset.map(
        prepare_features,
        batched=True,
        remove_columns=raw_dataset.column_names,
    )

    # dataloader（與你原方式一致）
    def collate_fn(batch):
        return {
            "input_ids": torch.tensor([f["input_ids"] for f in batch]),
            "attention_mask": torch.tensor([f["attention_mask"] for f in batch]),
            "token_type_ids": torch.tensor([f["token_type_ids"] for f in batch])
            if "token_type_ids" in batch[0] else None,
        }

    dataloader = DataLoader(features, batch_size=4, collate_fn=collate_fn)

    # 推論
    print("👉 開始 Stage2 推論 (答案預測, 含所有候選) ...")
    all_start_logits, all_end_logits = [], []
    for batch in tqdm(dataloader, desc="Running inference"):
        batch = {k: v.to(device) for k, v in batch.items() if v is not None}
        with torch.no_grad():
            outputs = model(**batch)
            all_start_logits.append(outputs.start_logits.cpu().numpy())
            all_end_logits.append(outputs.end_logits.cpu().numpy())

    start_logits = np.concatenate(all_start_logits, axis=0)
    end_logits = np.concatenate(all_end_logits, axis=0)

    # 後處理：讓 utils_qa 幫我們建 nbest，以利比較 cand0 vs cand1 分數          # [NEW]
    print("👉 後處理答案（生成 nbest 以供比較） ...")
    tmp_out = "./tmp_stage2_top2"  # 會寫 predictions.json 與 nbest_predictions.json
    os.makedirs(tmp_out, exist_ok=True)

    _ = postprocess_qa_predictions(
        examples=raw_dataset,              # 注意：這裡用展平後的 raw examples
        features=features,
        predictions=(start_logits, end_logits),
        n_best_size=20,
        max_answer_length=30,
        output_dir=tmp_out,               # 必須指定目錄才能輸出 nbest 檔
    )

    # 讀回 nbest，格式：{example_id: [ {text, (score|start_logit|end_logit|probability)…}, ... ] }  # [FIX]
    with open(os.path.join(tmp_out, "nbest_predictions.json"), "r", encoding="utf-8") as f:
        nbest = json.load(f)

    # 👉 安全取分：有 score 用 score；沒 score 就用 start+end；再不行用 probability；最後 0   # [FIX]
    def cand_score(cand: dict) -> float:
        if not cand:
            return float("-inf")
        if "score" in cand:
            return cand["score"]
        se = 0.0
        if "start_logit" in cand:
            se += cand["start_logit"]
        if "end_logit" in cand:
            se += cand["end_logit"]
        if se != 0.0:
            return se
        if "probability" in cand:
            return cand["probability"]
        return 0.0

    # 以「題目 id」為單位，從 cand0/cand1 中挑分數較高者                              # [FIX]
    print("👉 以 nbest 分數挑出每題最佳答案 ...")
    best_answer_by_qid = {}
    for ex in flat_examples:
        exid = ex["id"]            # 例如 "q123__cand0"
        qid = exid.split("__")[0]  # "q123"

        cand_list = nbest.get(exid, [])
        cand_best = cand_list[0] if cand_list else {"text": "", "start_logit": 0.0, "end_logit": 0.0}

        # 用 cand_score 比較，而不是 cand_best["score"]
        if (qid not in best_answer_by_qid) or (cand_score(cand_best) > cand_score(best_answer_by_qid[qid])):
            best_answer_by_qid[qid] = cand_best


    # 存成 CSV
    print(f"👉 輸出最終結果到 {output_file} ...")
    out_dir = os.path.dirname(output_file)
    if out_dir:  # 防止 output_file 只有檔名時 os.makedirs("") 失敗                  # [NEW]
        os.makedirs(out_dir, exist_ok=True)

    df = pd.DataFrame([(qid, info["text"]) for qid, info in best_answer_by_qid.items()],
                      columns=["id", "answer"])
    df.to_csv(output_file, index=False, encoding="utf-8")

    print("✅ Stage2 完成: 已輸出最終 CSV\n")


# =============================
# Main: 整合兩階段
# =============================
if __name__ == "__main__":
    # 讀入命令列參數
    if len(sys.argv) != 4:
        print("Usage: python predict.py <context.json> <test.json> <prediction.csv>")
        sys.exit(1)

    context_path, test_path, output_file = sys.argv[1:4]

    print("\n🚀 開始整合推論流程 ...")

    # Stage 1（回傳 Top-2）
    stage1_top2 = run_stage1(context_path, test_path)  # {qid: [top1_idx, top2_idx]}   # [CHANGED]

    # Stage 2（對 Top-2 各跑 QA，分數決勝）
    run_stage2(stage1_top2, context_path, test_path, output_file=output_file)         # [CHANGED]

    print("🎉 全部完成！最終結果已生成 ✅")
