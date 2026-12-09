#!/usr/bin/env bash
# Chạy lại toàn bộ project (cần GPU để fine-tune DistilBERT trong thời gian hợp lý)
set -e
cd "$(dirname "$0")"
pip install -r requirements.txt
python src/evaluation.py --config configs/config.yaml
python src/application.py --file demo/examples.txt --out demo/demo_output.txt
