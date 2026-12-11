# Өгөгдлийн сан цуглуулах pipeline

Зорилт: **10 хүн, нийт ~8 цаг** монгол хэлний чөлөөт яриа (багш/лекторуудын YouTube хичээл).
Хуваалт: **70/15/15, speaker-disjoint** (нэг хүн зөвхөн нэг split-д).

## 1. Drive дээрх хавтасны бүтэц

```
MyDrive/mn_speech_cleanup/
├── scripts/                 common.py, download.py, scan_local.py, segment.py, split.py, report.py, asr.py, check_asr.py, build_labels.py,
│                            compare_asr.py, features.py, baseline.py, decide.py, edit.py, clean_video.py
├── notebooks/               collect_dataset.ipynb  (Colab-аар нээнэ)
├── _cookies/                cookies.txt (шаардлагатай үед л; хэнтэй ч хуваалцахгүй)
└── data/
    ├── sources.csv          ← ТА БӨГЛӨНӨ: нэг мөр = нэг YouTube бичлэг
    ├── sources_example.csv  жишээ
    ├── incoming/            (сонголтоор) өөрөө татсан mp4 файлууд
    ├── raw/                 эх аудио (m4a/webm)                 SPK01_R01.webm
    ├── wav16k/              бүтэн бичлэг, 16 kHz mono 16-bit     SPK01_R01.wav
    ├── segments/SPK01/      10–30 сек хэсгүүд                    SPK01_R01_0001.wav
    ├── asr/                 Whisper JSON (дараагийн шат)
    ├── labeled/             тэмдэглэгээ CSV (дараагийн шат)
    ├── manifest/            recordings.csv, segments.csv, metadata.json
    ├── splits/              train/val/test_speakers.txt, split.json (царцсан)
    └── _private/            жинхэнэ нэр, гарчиг, зөвшөөрлийн бичиг. НИЙТЭД ГАРГАХГҮЙ
```

Colab дээрх зам: `/content/drive/MyDrive/mn_speech_cleanup`
Локал дээр: дурын хавтас, `--root` эсвэл `MNSC_ROOT` орчны хувьсагчаар заана.

## 2. Ажиллуулах

**Colab (санал болгох):** `notebooks/collect_dataset.ipynb`-г Drive дээрээс давхар товшоод "Open with → Google Colaboratory". Нүдийг дарааллаар.

**Локал (Linux/macOS/Windows, Python ≥3.9, ffmpeg суусан):**
```bash
pip install -U yt-dlp silero-vad soundfile numpy
export MNSC_ROOT=~/mn_speech_cleanup        # Windows: set MNSC_ROOT=...
python scripts/download.py --probe          # хугацааг л шалгана
python scripts/download.py                  # татах + 16k WAV
python scripts/segment.py                   # VAD сегмент
python scripts/split.py --dry-run && python scripts/split.py
python scripts/report.py
```
Google Drive for Desktop суулгасан бол `MNSC_ROOT`-ийг Drive доторх хавтас руу заахад шууд синк хийгдэнэ.

Бүх скрипт **дахин ажиллуулахад аюулгүй**: татсан/хуваасан бичлэгийг алгасна, manifest файл бүрийн дараа хадгалагдана (Colab тасарсан ч алдахгүй).

| Скрипт | Юу хийдэг | Гаралт |
|---|---|---|
| `download.py` | yt-dlp-ээр хамгийн сайн аудиог татаж, trim хийж, ffmpeg-ээр 16 kHz mono PCM16 WAV болгоно. `--probe` нь татахгүйгээр хугацааг тооцно | `raw/`, `wav16k/`, `manifest/recordings.csv`, `_private/sources_private.csv` |
| `segment.py` | silero-vad (эсвэл `--vad ffmpeg` silencedetect)-ээр ярианы хэсгийг олж, **чимээгүй хэсгийн дунд** таслан 10–30 сек хэсэг болгоно. 4 сек-ээс урт завсар заавал таслана; 30 сек-ээс урт тасралтгүй ярианы хамгийн нам дуутай цэгээр таслана; 3 сек-ээс богино үлдэгдлийг хаяна | `segments/SPKxx/`, `manifest/segments.csv` |
| `split.py` | Бүх хувилбарыг шалгаж 70/15/15 (цагаар)-д хамгийн ойр, train болон test-д хоёр хүйс орсон хуваалтыг сонгоно. Нэг бичсэний дараа царцана | `splits/`, manifest-ийн `split` багана |
| `report.py` | Хүн/split тус бүрийн цаг, зорилтод хүрсэн хувь, зөвшөөрлийн төлөв | `manifest/metadata.json` |

> Сегмент доторх завсар, "аан/өө"-г **зориуд үлдээдэг**. Эдгээр нь цэвэрлэгээний загварын сурах ёстой зүйл. VAD нь зөвхөн *хаана тасдах*-ыг шийднэ.

### Бэлэн татсан mp4 (эсвэл бусад видео/аудио) файлаас эхлэх бол

YouTube-ээс дахин татах шаардлагагүй. `sources.csv`-ийн `path` баганад файлын замыг бичвэл `download.py` нь тэр файлыг шууд 16 kHz WAV болгоно (татахгүй, таны файлыг зөөх, устгахгүй).

```bash
# 1) файлуудаа нэг хавтсанд хийнэ, жишээ нь mn_speech_cleanup/data/incoming/
# 2) хавтсыг уншуулж sources.csv-д мөр нэмүүлнэ
python scripts/scan_local.py --root . data/incoming
# 3) sources.csv-г нээж мөр бүрийн speaker_id, gender, age_group, consent-ийг бөглөнө
#    (мэдэж байгаа бол эх YouTube линкийг url баганад бичнэ: зөвхөн эх сурвалжийн бүртгэлд)
# 4) цааш нь ердийнхөөрөө
python scripts/download.py --root . --probe
python scripts/download.py --root .
```
`path` нь бүтэн зам (`D:/lectures/a.mp4`) эсвэл ROOT-оос харьцангуй зам байж болно. Нэг `sources.csv`-д url болон path мөрийг хольж болно.
Файлын нэр, зам нь багшийн нэрийг агуулж болзошгүй тул зөвхөн `_private/sources_private.csv`-д хадгалагдана.

## 3. Manifest-ийн схем

**`sources.csv`** (оролт, та бөглөнө)

| багана | жишээ | тайлбар |
|---|---|---|
| speaker_id | SPK01 | анонимчилсан. Нэр ↔ SPK холбоосыг зөвхөн `_private/speaker_key.csv`-д |
| url | https://www.youtube.com/watch?v=… | нэг бичлэг (playlist биш) |
| path | data/incoming/lecture1.mp4 | бэлэн байгаа файл (url-ийн оронд). Бөглөвөл татахгүй |
| gender | M / F | |
| age_group | 30-39 | ойролцоо бүлэг |
| consent | yes / pending / no | `no` бол татахгүй |
| license | standard-youtube / cc-by | |
| trim_start / trim_end | 0:45 / 38:10 | intro хөгжим, асуулт-хариулт, outro хасах |
| split | (хоосон) | гараар тогтоох бол train/val/test |
| notes | Алгоритм лекц 3 | |

**`manifest/recordings.csv`** — нэг мөр = нэг бичлэг
`recording_id, speaker_id, source_url, gender, age_group, consent, license, trim_start, trim_end, orig_duration_sec, duration_sec, raw_path, wav_path, split, downloaded_at, notes`

**`manifest/segments.csv`** — нэг мөр = нэг сегмент (сургалтын гол manifest)
`segment_id, recording_id, speaker_id, split, start_sec, end_sec, duration_sec, speech_sec, wav_path, vad, asr_path, label_status`
- `start_sec/end_sec` нь `wav16k/` бүтэн бичлэг дээрх байрлал (trim хийсний дараах цаг)
- `speech_sec` — VAD-ын илрүүлсэн цэвэр яриа
- `asr_path`, `label_status` (todo/done) — дараагийн шатанд бөглөгдөнө
- Бүх зам `ROOT`-оос харьцангуй, тиймээс хавтсыг зөөхөд эвдрэхгүй

**`manifest/metadata.json`** — dataset card: аудио формат, сегментийн статистик, нийт цаг, split тус бүрийн цаг, хүн тус бүрийн хүйс/нас/цаг/зөвшөөрөл.

**`_private/sources_private.csv`** — гарчиг, суваг, огноо (багшийн нэр орсон байж магадгүй тул тусад нь).
`_private/speaker_key.csv`-г гараар үүсгэж `speaker_id, real_name, contact, consent_date, consent_file` гэж хөтөлнө.

## 4. 8 цагт хүрэх тооцоо

Зорилт 8 цаг = 480 мин ÷ 10 хүн = **хүн бүрт ~48 мин ашиглагдах яриа**.
Лекцэд intro/outro, сурагчийн асуулт, слайд сольж буй урт чимээгүй хэсэг байдаг тул trim + VAD-ын дараа
түүхий хугацааны **~75–80%** үлдэнэ гэж тооцвол **хүн бүрт ~60–65 мин, нийт ~10–11 цаг түүхий** бичлэг хэрэгтэй.

| Бичлэгийн урт | 1 хүнд хэдэн бичлэг | 10 хүнд нийт бичлэг | Түүхий нийт | Ашиглагдах (~78%) |
|---|---|---|---|---|
| 15 мин | 4–5 | ~45 | ~11 ц | ~8.6 ц |
| 25–30 мин | 2–3 | ~25 | ~11 ц | ~8.6 ц |
| 45 мин | 1–2 (1 бүтэн + 20 мин) | ~15 | ~10.5 ц | ~8.2 ц |
| 60–90 мин (бүтэн лекц) | 1 (trim-ээр 65 мин) | 10 | ~10.8 ц | ~8.4 ц |

**Зөвлөмж:** хүн бүрээс **2–3 өөр хичээл, тус бүр 20–40 мин** (сэдэв, бичлэгийн нөхцөл олон янз байх тусам сайн).
Нэг хүн нийт цагийн ~15%-иас (≈72 мин) хэтрэхгүй байх — эс бөгөөс загвар тэр хүний ярианд дасна.

Хуваалт (10 хүн × ~48 мин): **train 7 хүн (~5.6 ц), val 1 (~0.8 ц), test 2 (~1.6 ц)**. 10 хүнийг хүнээр нь хуваах тул яг 70/15/15 гарахгүй;
`split.py` цагаар нь хамгийн ойрыг сонгоно. Хүйсийн тэнцвэр: **5 эр / 5 эм** байвал test-д 1 эр + 1 эм оруулах боломжтой.

`download.py --probe` нь татахаас өмнө энэ тооцоог таны жагсаалт дээр шууд гаргана.

> Тэмдэглэгээний тухай: 8 цагийг бүгдийг нь Whisper-ээр транскрипц хийнэ, гэхдээ гараар тэмдэглэх (FILLER/REPEAT…) нь
> бодитоор **2–3 цаг**. Test хүмүүсийг бүрэн, train хүн бүрээс ~10–15 мин тэмдэглэхийг санал болгоно.

## 5. Бичлэг сонгох шалгуур

**Тохиромжтой ✅**
- Нэг үндсэн илтгэгч ярьж байгаа (бичлэгийн ≥90%)
- **Чөлөөт, тайлбарласан яриа** — "аан, өө, тэгээд" гарч байвал сайн тэмдэг
- Микрофон ойр (энгэрийн/толгойн мик), цуурай бага, арын шуугиан бага
- Арын хөгжимгүй (intro хөгжмийг `trim_start`-аар хасаж болно)
- Монгол хэл (нэр томъёо англиар холих нь хэвийн)
- Монтаж хийгээгүй, нэг дор бичсэн бичлэг

**Тохиромжгүй ❌**
- **Монтажлаж "аан"-ыг нь аль хэдийн хассан** бичлэг (jump cut ихтэй YouTube видео) — бидний сурах зүйл байхгүй
- Цаасаар/слайдаар уншсан яриа, мэдээ, диктор, дубляж, TTS
- Хэлэлцүүлэг, ярилцлага, панел (олон хүн давхцаж ярьдаг)
- Бүтэн турш арын хөгжимтэй
- Монгол хадмалтай гадаад хэлний бичлэг
- Ихэнх нь сурагчийн асуулт, эсвэл хүчтэй цуурай/шуугиантай (танхимын ард тавьсан утсаар бичсэн)
- Zoom бичлэг маш шахагдсан, тасалдалтай бол

**Хурдан шалгах арга:** бичлэгийн эхэн, дунд, төгсгөлөөс 1 мин сонсоно. Минутад хэд хэдэн "аан/өө", гацалт, давталт сонсогдож, нэг л хүн тод сонсогдож байвал авна.

## 6. Ёс зүй, зөвшөөрөл (тайланд орно)
- Багш бүрээс **бичгээр** (имэйл ч болно) "зөвхөн судалгааны зорилгоор" ашиглах зөвшөөрөл авч `_private/`-д хадгална, `consent=yes` болгоно.
- `consent=pending` хүний өгөгдлийг тайлан, демо, нийтийн газар гаргахгүй.
- Транскрипц дээр хувийн мэдээлэл (оюутны нэр, утас) гарвал далдална.
- `_private/`, `_cookies/`, `raw/`-ийг хэзээ ч нийтэд хуваалцахгүй; dataset-ийг гаргахдаа зөвхөн `segments/`, `manifest/` (url-гүй хувилбар).

## 7. Whisper-ээр бичвэрт буулгах (asr.py, check_asr.py)

Сургалт биш: Whisper large-v3-ийг бэлэн байгаагаар нь ашиглан сегмент бүрийг **үгийн timestamp**-тэй бичвэрт буулгана.

```bash
pip install faster-whisper "numpy<2"        # numpy-г 2 болгохгүй
nvidia-smi                                   # GPU байгаа эсэх

python scripts/asr.py --sample 5             # 1) хүн бүрээс 5 сегмент (~15 мин аудио)
python scripts/check_asr.py --audacity 5     # 2) чанарыг шалгах
python scripts/asr.py                        # 3) бүгдийг (үргэлжлүүлж болно, Ctrl+C аюулгүй)
python scripts/check_asr.py
```

Хурд (ойролцоо): NVIDIA GPU дээр 10 цаг ≈ 30–60 мин; зөвхөн CPU бол `--model medium` эсвэл `small`.
Гаралт: `data/asr/SPKxx/<segment_id>.json` (үг бүрийн start/end/prob; `offset_sec`-ийг нэмбэл бүтэн бичлэг дээрх цаг).

**Prompt:** Whisper "аан, өө"-г хасаж цэвэр текст бичих хандлагатай. Тиймээс filler агуулсан prompt өгдөг (`--no-prompt`-оор унтраана).

**check_asr.py юу хэмждэг вэ** (silero-vad-ыг хараат бус лавлагаа болгоно):

| Үзүүлэлт | Сайн | Муу бол юу гэсэн үг |
|---|---|---|
| filler/мин | ≥ 1 | Whisper аан/өө-г хасаж байна |
| орхисон яриа % | < 10 | VAD яриа гэсэн хэсэгт үг алга: орхигдсон үг/filler |
| чимээгүйд % | < 15 | Үгийн цаг чимээгүй хэсэг рүү хазайж байна |
| халлюц | 0 | Нэг үг 4+ удаа давтагдсан эсвэл prompt-ийг хуулсан |

`--audacity 5` нь `data/asr/_check/main/audacity/`-д WAV + label файл гаргана. Audacity-д WAV-аа нээгээд **File → Import → Labels** -аар `*_words.txt`, `*_missed.txt`-г оруулж үгийн хил зөв эсэхийг нүдээр, чихээр шалгана.

## 8. Видео цэвэрлэх: дүрмийн baseline (clean_video.py)

Ямар ч видео өгөхөд бүх шатыг дараалан ажиллуулна: VAD → Whisper → онцлог шинж → baseline → шийдвэр → FFmpeg.
```bash
python scripts/clean_video.py Data/7.mp4 --dry-run     # эхлээд зөвхөн тайлан
python scripts/clean_video.py Data/7.mp4               # -> Data/7_clean.mp4
python scripts/clean_video.py Data/7.mp4 --threshold 0.9 --max-pause 0.8
```
Whisper зөвхөн нэг удаа ажиллана (`7_clean_work/words.json`-д хадгална), тиймээс өөр тохиргоогоор дахин ажиллуулахад хэдхэн секунд л орно.

| Шат | Файл | Дүрэм |
|---|---|---|
| Онцлог шинж | features.py | үг + `<GAP>`; pause_before/after, duration, is_repeat, is_filler |
| Baseline | baseline.py | FILLER 0.95 · REPEAT (дараагийнхтайгаа ижил) 0.90 · за/тэгээд/нөгөө filler-ийн хажууд эсвэл завсартай 0.80 · `<GAP>` 0.70 |
| Шийдвэр | decide.py | ≥ 0.75 → нэгтгэх → чимээгүйн дунд хүртэл тэлэх → 1 сек-ээс урт завсрыг 0.3 сек болгох → 200 мс-ээс богино тайралтыг хасах → 25%-иас их бол **тайрахгүй** |
| Засвар | edit.py | аудио, видеог хамт тайрна; join бүр 25+25 мс fade; кадрын хилд тааруулдаг тул хэдэн зуун тайралттай ч sync алдагдахгүй |

Тайлан: `<нэр>_work/report.txt` (тайралт бүрийн цаг, хассан үгс, шалтгаан), `report.json`, `tokens.csv`.


## 9. Үнэлгээ ба neural загвар (evaluate.py, train.py)

Хүний хүснэгтийг бүрэн тэмдэглэж дуусмагц `data/labeled/todo/SPKxx.csv`-г `data/labeled/done/` руу хуулна. Скриптүүд зөвхөн `done/`-г уншина.

```bash
python scripts/evaluate.py --split val --sweep                 # baseline: threshold бүрийн P/R/F1
python scripts/evaluate.py                                     # baseline: TEST
python scripts/train.py                                        # XLM-RoBERTa сургах (RTX 4050: хэдэн минут)
python scripts/evaluate.py --pred-dir data/predictions/xlmr    # загвар: TEST
python scripts/clean_video.py Data/7.mp4 --classifier models/xlmr
```

| | Юу хийдэг вэ |
|---|---|
| evaluate.py | Хасах vs үлдээх P/R/F1, анги тус бүрийн P/R/F1 + macro-F1, confusion matrix, хүн тус бүр, threshold sweep → `reports/eval_<систем>_<split>.md/.json`. Accuracy-г зориуд гаргадаггүй (бүгдийг KEEP гэхэд ~90% болно). |
| train.py | Үг бүрийг 48 үгийн цонхонд (зүүн, баруун контексттой) XLM-RoBERTa-аар кодлоод, түр зогсолт, үргэлжлэх хугацаа, ASR итгэл, `<GAP>`, давталт зэрэг 9 тоон онцлогтой нийлүүлж 5 ангилалд хуваана. Train хүмүүсээр сургаж, val хүмүүсээр шилдэг epoch болон threshold-оо сонгоно (precision ≥ 0.80 байх нөхцөлтэйгээр хамгийн өндөр F1). Test хүмүүсийг зөвхөн таамаглана. |
| `--hybrid` | Давталтыг дүрмээр, бусдыг загвараар шийднэ. «Дараагийн үгтэй ижил» гэдэг нь текстээс бүрэн тодорхойлогддог тул загвар сурах зүйл байхгүй, практикт сурдаг ч үгүй: 768 хэмжээст утгын дэргэд нэг хоёртын шинж дарагддаг. Дүрэм ажилласан газарт түүний шийдэл загварынхыг дарна. |
| clean_video.py `--classifier` | Дүрмийн baseline-ийн оронд сургасан загварыг ашиглана. Давталтыг анхдагчаар дүрмээр шийднэ (`--no-hybrid` гэвэл болихгүй). Threshold нь val дээр тааруулсан утга (`models/xlmr/config.json`). Сургасны дараа интернет хэрэггүй. |

Дипломын харьцуулалтыг гурван системээр гаргана:
```bash
python scripts/evaluate.py                                          # 1. дүрмийн baseline
python scripts/train.py --epochs 20                                 # 2. загвар
python scripts/evaluate.py --pred-dir data/predictions/xlmr
python scripts/train.py --predict-only --hybrid                     # 3. эрлийз
python scripts/evaluate.py --pred-dir data/predictions/xlmr_hybrid
```

Шударга харьцуулалтын тулд баseline болон загвар хоёулаа ижил test хүмүүс, ижил хүснэгт, ижил `<GAP>` токен дээр үнэлэгдэнэ.

**6 ГБ видео картад багтаах нь.** XLM-RoBERTa-base-ийн 278 сая параметрийн 192 сая нь 250 мянган үгийн embedding хүснэгт. Анхдагчаар түүнийг царцаадаг (градиент ч, Adam-ын төлөв ч хэрэггүй болж ~2.3 ГБ хэмнэнэ), дээр нь gradient checkpointing хэрэглэж, багцыг 4 болгоод 2 алхмаар хуримтлуулдаг. RTX 4050 (6 ГБ) дээр ийнхүү багтана. Санах ой дутвал `--batch 2 --grad-accum 4`, цаашид `--max-len 128`. Карт том бол `--train-embeddings --no-checkpointing --batch 8` гэвэл арай сайн үр дүн, хурдан гарна.

## 10. Бичвэрийн найдвартай байдал (asr_quality.py)

WER/CER нь **эталон бичвэр** шаарддаг: хүн сонсоод, яг хэлснээр нь бичсэн текст. Whisper-ийн гаралтаас эталон «зохиовол» түүний өөртэйгөө харьцуулсан WER нь 0 болох тул юу ч хэмжихгүй. Тиймээс эталонгүйгээр хэмжиж болох зүйлсийг тайлагнана:

```bash
python scripts/asr.py --tag medium --model medium --sample 20   # хоёр дахь санал
python scripts/asr_quality.py --tag medium                      # тайлан
```

| Хэмжигдэхүүн | Юу гэсэн үг |
|---|---|
| Хоёр моделийн зөрүү (CER) | large-v3 ба medium ижил сегментийг хэрхэн өөрөөр бичсэн. Хоёр систем зөрж байвал дор хаяж нэг нь буруу, тиймээс энэ нь **алдааны доод хязгаар**. WER биш. |
| Дундаж итгэл | Whisper өөрөө мэдэгдсэн үгийн магадлал, хүн тус бүрээр. 0.5-аас доош үгийн хувь. |
| Хамрах хүрээ | check_asr.py-ийн тоонууд: бичигдээгүй яриа 5.7%, чимээгүйд унасан үг 11.6%, цагийн алдаа 1.2%. |

Жинхэнэ WER хэрэгтэй бол хүн сонсож бичих өөр арга байхгүй. Үүнд дэмжлэг:
```bash
python scripts/asr_quality.py --pick 10 --reference refs   # test хүн тус бүрээс 10 сегмент
# refs/README.md-д заасан файлуудыг сонсож бичнэ (хүн тус бүр ~5 минут)
python scripts/asr_quality.py --reference refs             # жинхэнэ CER/WER
```
Дипломд бичих үг: «Эталон бичвэр N минутын хэмжээнд хүний хүчээр бэлтгэгдсэн, үүн дээр CER x%. Бүрэн корпус дээр эталон байхгүй тул хоёр моделийн зөрүү (y%) болон моделийн итгэлийг (z) найдвартай байдлын шууд бус хэмжүүр болгон тайлагналаа.»

## 11. Хэрэглэгчийн интерфэйс (app.py)

Командын мөр мэдэхгүй хүн ч хэрэглэж болох локал веб интерфэйс. Видео хаяхад цэвэрлэгдсэнээ буцаана.

```bash
pip install flask
python scripts/app.py                            # дүрмийн системээр
python scripts/app.py --classifier models/xlmr   # сургасан загвараар (анхдагч)
```
Хөтчөөр `http://127.0.0.1:7860` нээнэ.

| | |
|---|---|
| Хаана ажилладаг | Зөвхөн таны компьютер (`127.0.0.1`). Видео хаана ч илгээгдэхгүй. Лекцийн бичлэг нэр бүхий хүний дуу хоолой агуулдаг тул энэ нь ёс зүйн шаардлага. |
| Юу харуулдаг | Эх урт, шинэ урт, хассан хугацаа ба хувь, үгийн тайралтын хувь, шалтгааны тоо, тайралт бүрийн цаг ба хассан үг. |
| Юу тохируулж болох | Систем (дүрэм эсвэл загвар), босго, урт завсрын хязгаар, богиносгосон завсар, `<GAP>` тайрах эсэх, 25%-ийн хязгаарыг зөвшөөрөх эсэх. |
| Хаана хадгалагддаг | `webapp_jobs/<id>/` дотор эх файл, `cleaned.mp4`, `report.txt`, `report.json`, `tokens.csv`. Тайралт бүрийг дараа нь шалгах боломжтой. |

Нэг зэрэг нэг л бичлэг боловсруулна (Whisper бүтэн GPU шаарддаг). 10 минутын бичлэг RTX 4050 дээр ~3 минут. Нэг бичлэгийг хоёр дахь удаа өөр тохиргоогоор цэвэрлэхэд Whisper дахин ажиллахгүй.
