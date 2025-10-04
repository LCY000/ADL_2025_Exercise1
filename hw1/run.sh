#!/bin/bash
# run.sh
# 用法: bash run.sh <context.json> <test.json> <prediction.csv>

set -e

CONTEXT=$1
TEST=$2
OUTPUT=$3

python3 ./predict.py $CONTEXT $TEST $OUTPUT
# ./.venv/bin/python ./predict.py $CONTEXT $TEST $OUTPUT