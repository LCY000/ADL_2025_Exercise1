#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
predict.py
----------
整合兩階段推論：
1. Stage 1: Multiple Choice 模型，從四個段落選出最相關的一段（此版本支援「Top-K」與「跳過MC」）  # [CHANGED]
2. Stage 2: QA 模型，根據 Stage1 的候選段落各自預測答案，最後用 nbest 分數決勝
最終輸出 CSV 檔 (prediction.csv)，符合助教評測格式

使用方式：
  python predict.py <context.json> <test.json> <prediction.csv> [--bypass-mc] [--top-k 2]

  範例：
  - 正常（MC Top-2）：         python predict.py context.json test.json prediction.csv
  - MC Top-4：                 python predict.py context.json test.json prediction.csv --top-k 4
  - 完全跳過MC（四段都跑QA）：python predict.py context.json test.json prediction.csv --bypass-mc --top-k 4
"""

import sys
import os
import json
import argparse  # [NEW]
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
def run_stage1(context_path, test_path, model_path="./model1/model_mc",
               top_k=2, bypass_mc=False):  # [CHANGED]
    """
    使用 Multiple Choice 模型選段落，或完全跳過 MC。
    回傳: dict[id] = [idx0, idx1, ... idx(K-1)]  （由高到低）
    - 若 bypass_mc=True，直接回傳 [0,1,2,3][:top_k]，完全不載入/呼叫 MC 模型。  # [NEW]
    """

    print("\n==============================")
    print(" [Stage 1] 段落選擇開始")
    print("==============================")

    # 讀取測試檔 & context（不論是否 bypass，都需要知道段落數量/ID）
    print("👉 載入測試資料與 context.json ...")
    with open(test_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    with open(context_path, "r", encoding="utf-8") as f:
        context = json.load(f)

    # [NEW] 完全跳過 MC：每題直接回傳前 top_k 個段落索引（最多 4 個）
    if bypass_mc:
        k = min(int(top_k), 4)
        print(f"⚠️  跳過 MC：每題直接以 Top-{k}（不排序）送進 QA（等同全部四段跑QA若 k=4）")
        return {ex["id"]: list(range(k)) for ex in raw_data}

    # ===== 走 MC 流程 =====
    dataset = Dataset.from_list(raw_data)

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
    model.eval()  # [NEW] 明確設定 eval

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
            truncation="only_second",  # [CHANGED] 避免截到 question
            padding="max_length", max_length=512
        )
        # 還原成 (batch_size, 4, seq_len)
        result = {k: [v[i:i+4] for i in range(0, len(v), 4)]
                  for k, v in tokenized.items()}
        result["id"] = examples["id"]
        return result

    tokenized = dataset.map(preprocess_function, batched=True)

    # 推論
    print(f"👉 開始 Stage1 推論 (選段落 Top-{top_k}) ...")  # [CHANGED]
    trainer = Trainer(model=model, tokenizer=tokenizer)  # [CHANGED] 用 tokenizer 參數較通用
    predictions = trainer.predict(tokenized)
    logits = predictions.predictions  # 形狀約為 [num_examples, 4]

    # 由每題四個分數中取 Top-K（由高到低）
    k = min(int(top_k), 4)
    topk_indices = np.argsort(logits, axis=1)[:, -k:][:, ::-1]  # shape [N, K]

    print("✅ Stage1 完成: 已選出每題的候選段落\n")
    return {ex["id"]: list(map(int, tk))
            for ex, tk in zip(dataset, topk_indices)}


# =============================
# Stage 2: QA 預測（對候選各跑一次，用 nbest 分數決勝）
# =============================
def run_stage2(stage1_topk, context_path, test_path,
               model_path="./model2/model_qa",
               output_file="prediction.csv"):
    """
    使用 QA 模型做最終答案推論（Top-K 融合；若 bypass_mc=True 則等於四段都跑）
    流程：
      1) 展平成「每題 K 個候選段落」的 QA examples（id: qid__cand{0..K-1}）
      2) 一次性 tokenize + 推論
      3) 用 utils_qa.postprocess_qa_predictions 產生 nbest
      4) 每題比較所有候選的 nbest[0] 分數（容錯 score），取分數最高的 text
    輸出: prediction.csv
    """

    print("\n==============================")
    print(" [Stage 2] QA 預測開始（Top-K 融合）")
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

    # === 根據 Stage1 Top-K，展平成「每題 K 個候選」的 QA examples（SQuAD 格式） ===
    print("👉 根據 Stage1 候選，建立展平後的 QA 格式資料 ...")
    flat_examples = []
    for example in test_data:
        qid = example["id"]
        question = example["question"]
        pids = example["paragraphs"]
        idx_list = stage1_topk[qid]  # [idx0, idx1, ...]
        for rank, idx in enumerate(idx_list):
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
    doc_stride = 196  # 建議比 128 大，降低邊界切割風險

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

        # —— 只保留 context 的 offsets，其他（question/special）設成 None ——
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

    # dataloader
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

    # 後處理：讓 utils_qa 建 nbest，以利各候選分數比較
    print("👉 後處理答案（生成 nbest 以供比較） ...")
    tmp_out = "./tmp_stage2_topk"  # 會寫 predictions.json 與 nbest_predictions.json  # [CHANGED]
    os.makedirs(tmp_out, exist_ok=True)

    _ = postprocess_qa_predictions(
        examples=raw_dataset,      # 展平後的 raw examples
        features=features,
        predictions=(start_logits, end_logits),
        n_best_size=20,
        max_answer_length=30,
        output_dir=tmp_out,        # 必須指定目錄才能輸出 nbest 檔
    )

    # 讀回 nbest
    with open(os.path.join(tmp_out, "nbest_predictions.json"), "r", encoding="utf-8") as f:
        nbest = json.load(f)

    # 安全取分：有 score 用 score；沒 score 就用 start+end；再不行用 probability；最後 0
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

    # 以「題目 id」為單位：從所有候選（cand0..candK-1）中挑分數最高者
    print("👉 以 nbest 分數挑出每題最佳答案 ...")
    best_answer_by_qid = {}
    for ex in raw_dataset:  # raw_dataset 與 flat_examples 對應
        exid = ex["id"]            # 例如 "q123__cand0"
        qid = exid.split("__")[0]  # "q123"
        cand_list = nbest.get(exid, [])
        cand_best = cand_list[0] if cand_list else {"text": "", "start_logit": 0.0, "end_logit": 0.0}

        if (qid not in best_answer_by_qid) or (cand_score(cand_best) > cand_score(best_answer_by_qid[qid])):
            best_answer_by_qid[qid] = cand_best

    # 存成 CSV
    print(f"👉 輸出最終結果到 {output_file} ...")
    out_dir = os.path.dirname(output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    df = pd.DataFrame([(qid, info["text"]) for qid, info in best_answer_by_qid.items()],
                      columns=["id", "answer"])
    df.to_csv(output_file, index=False, encoding="utf-8")

    print("✅ Stage2 完成: 已輸出最終 CSV\n")


# =============================
# Main: 整合兩階段
# =============================
if __name__ == "__main__":
    # [NEW] argparse 讀取可選旗標
    parser = argparse.ArgumentParser(description="Two-stage QA with optional MC bypass / Top-K.")
    parser.add_argument("context_path")
    parser.add_argument("test_path")
    parser.add_argument("output_file")
    parser.add_argument("--bypass-mc", action="store_true",
                        help="完全跳過 Multiple Choice（四段都進 QA；可搭配 --top-k 限制 K≤4）")
    parser.add_argument("--top-k", type=int, default=4,
                        help="Stage1 取前 K 個段落（預設 4；若 --bypass-mc 則等同直接取前 K 個，K≤4）")
    parser.add_argument("--mc-model-path", type=str, default="./model1/model_mc",
                        help="Stage1 MC 模型路徑")
    parser.add_argument("--qa-model-path", type=str, default="./model_2_4/model_qa",
                        help="Stage2 QA 模型路徑")
    args = parser.parse_args()

    context_path = args.context_path
    test_path = args.test_path
    output_file = args.output_file

    print("\n🚀 開始整合推論流程 ...")
    print(f"🔧 設定：bypass_mc={args.bypass_mc}, top_k={args.top_k}, "
          f"mc_model_path={args.mc_model_path}, qa_model_path={args.qa_model_path}")

    # Stage 1（回傳 Top-K；若 bypass_mc=True，完全不載入/不使用 MC 模型）
    stage1_topk = run_stage1(context_path, test_path,
                             model_path=args.mc_model_path,
                             top_k=args.top_k,
                             bypass_mc=args.bypass_mc)

    # Stage 2（對 Top-K 各跑 QA，分數決勝）
    run_stage2(stage1_topk, context_path, test_path,
               model_path=args.qa_model_path,
               output_file=output_file)

    print("🎉 全部完成！最終結果已生成 ✅")
