#!/bin/bash
# Exit immediately if a command exits with a non-zero status
set -e

echo "[INFO] Installing required packages..."
pip3 install -r ./requirements.txt

echo "[INFO] Creating model directories..."
mkdir -p ./model1
mkdir -p ./model2

echo "[INFO] Downloading trained models..."
# 範例：從 Google Drive 下載 (gdown --id FILE_ID)
# 你要先把訓練好的模型壓縮成 zip 丟到雲端，再把 FILE_ID 換掉
python3 -m gdown --id 1eVBmLoI6bc4oc7Fsxrg0xzx_c-eRNq_U -O ./model_mc.zip
python3 -m gdown --id 1dB-S2j9ABCJkp4VJ2CZDECA3v1OyZDPn -O ./model_qa.zip

echo "[INFO] Unzipping models..."
unzip -o ./model_mc.zip -d ./model1
unzip -o ./model_qa.zip -d ./model2

echo "[INFO] Finished setup!"
