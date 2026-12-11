#!/usr/bin/env bash
# Zip-ийг "Tusliin ajil" дотор задлаад, энэ файлаас мөр мөрөөр нь хуулж ажиллуулна.
cd "/home/detsu/Documents/vscode/Tusliin ajil"
source /home/detsu/Documents/vscode/.venv/bin/activate
pip install yt-dlp silero-vad soundfile   # numpy-г шинэчлэхгүй (бусад сан эвдэрнэ)
export MNSC_ROOT="$PWD/dataset"

# 1) 13 mp4-г бүртгэнэ
python scripts/scan_local.py "$PWD/Data"
# 2) dataset/data/sources.csv-г нээж speaker_id, gender, age_group, consent бөглөнө

# 3) шалгах -> хувиргах -> хуваах
python scripts/download.py --probe
python scripts/download.py
python scripts/segment.py
python scripts/split.py --dry-run
python scripts/split.py
python scripts/report.py

# 4) Whisper-ээр бичвэрт буулгах
pip install faster-whisper "numpy<2"
nvidia-smi                                   # GPU байгаа эсэх
python scripts/asr.py --sample 5             # эхлээд хүн бүрээс 5 сегмент
python scripts/check_asr.py --audacity 5     # чанарыг шалгаж, гаралтыг Claude-д явуулна
python scripts/asr.py                        # дараа нь бүгдийг

# 5) Тэмдэглэгээний хүснэгт
python scripts/split.py --dry-run && python scripts/split.py   # хэрэв split.py хараахан бичээгүй бол
python scripts/check_asr.py                                    # бүх өгөгдөл дээрх ASR шалгалт
python scripts/build_labels.py                                 # data/labeled/todo/SPKxx.csv
# docs/annotation_guideline.md-г уншаад тэмдэглэж эхэлнэ

# 6) Эхний цэвэрлэсэн видео (дүрмийн baseline)
python scripts/clean_video.py Data/7.mp4 --dry-run    # тайлан: 7_clean_work/report.txt
python scripts/clean_video.py Data/7.mp4              # -> Data/7_clean.mp4

# 7) Тэмдэглэгээ дууссаны дараа: үнэлгээ, сургалт
#    Бүрэн тэмдэглэсэн хүснэгтийг data/labeled/todo/ -> data/labeled/done/ руу хуулна
python scripts/evaluate.py --split val --sweep          # baseline, val дээр
python scripts/evaluate.py                              # baseline, TEST дээр (тайлангийн тоо)
pip install transformers sentencepiece "numpy<2"
python scripts/train.py                                 # models/xlmr/, data/predictions/xlmr/
python scripts/evaluate.py --pred-dir data/predictions/xlmr    # загвар, TEST дээр
python scripts/train.py --predict-only --hybrid                 # давталтыг дүрмээр
python scripts/evaluate.py --pred-dir data/predictions/xlmr_hybrid
python scripts/clean_video.py Data/7.mp4 --classifier models/xlmr -o Data/7_clean_xlmr.mp4

# 8) Хэрэглэгчийн интерфэйс
pip install flask
python scripts/app.py --classifier models/xlmr        # http://127.0.0.1:7860
