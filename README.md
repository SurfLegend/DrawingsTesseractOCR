# DrawingsTesseractOCR

Распознавание сканов инженерных чертежей (титульный блок) локальной LSTM-моделью
Tesseract, обученной на шрифте **ГОСТ Тип А**.

В репозитории:

- **распознавание** папки со сканами (PDF/JPG/PNG/TIF) — `recognition/recognize.py`;
- **обезличивание сканов** (размытие всего текста кроме OCR-зон) — `blur_pdfs.py`;
- **полный конвейер обучения** модели Tesseract — `training/train.py`;
- **генератор тренировочных данных** — `training/generate_data.py`;
- **готовая модель** `tessdata/gost-mixed-long.traineddata` — распознавание «из коробки»;
- **шрифт** `fonts/ГОСТ тип А.ttf`, langdata и wordlist'ы в `training/`.

Итог работы распознавания для каждого скана:

- `names.txt` — пары «исходное имя → новое имя» (код + наименование);
- `errors.txt` — файлы с пустыми зонами;
- `*_results.json` — bbox зон, текст, confidence;
- debug-картинки зон (по желанию).

---

## Структура проекта

```
DrawingsTesseractOCR/
├── README.md                      ← эта инструкция
├── requirements.txt               ← зависимости Python
├── .gitignore
├── Dockerfile                     ← образ для Docker (распознавание на любой ОС)
├── docker-compose.yml             ← запуск через Docker: сервисы check / ocr
├── .dockerignore
├── LICENSE                        ← лицензия AGPL-3.0
├── fonts/
│   └── ГОСТ тип А.ttf             ← шрифт для генерации данных
├── tessdata/
│   └── gost-mixed-long.traineddata← готовая модель (распознавание «из коробки»)
├── recognition/
│   └── recognize.py               ← распознавание папки со сканами
├── blur_pdfs.py                   ← обезличивание сканов (размытие текста кроме зон)
├── training/
│   ├── train.py                   ← конвейер обучения (unicharset → lstm → traineddata)
│   ├── generate_data.py           ← генерация GT: текст → .tif/.box/.gt.txt
│   ├── langdata/                  ← numbers/puncs/wordlist + script unicharsets
│   ├── wordlists/                 ← исходные тексты для генерации
│   └── data/
│       ├── ground_truth/          ← 44 294 образца (.tif/.gt.txt/.box/.lstmf)
│       └── models/                ← сюда складываются обученные модели
└── examples/
    └── sample_scans_blurred/      ← 15 обезличенных сканов для проверки установки
        └── _previews/             ← PNG-превью сканов и обнаруженных зон
```

> **Не входит в репозиторий** (см. `.gitignore`): чистые сканы
> `examples/sample_scans/`, корпус реальных кодов и наименований `data/`,
> GT-датасет `training/data/ground_truth/` (44 294 образца, ~700 МБ) и
> локальные файлы с реальными данными: wordlist'ы `ВШЛК.txt` и `text.txt`,
> черновик презентации и отвергнутый PDF отчёта лежат в каталоге `_private/`
> (рядом с проектом, в git не попадает).
> GT-данные восстанавливаются генератором `training/generate_data.py` из
> публичных wordlist'ов (`words-r.txt`, `generated-terms.txt`, `joinedFile.txt`).

---

## Требования

| Компонент | Версия | Зачем |
|---|---|---|
| Python | 3.10+ | скрипты |
| Tesseract | **5.x** | распознавание; **с инструментами обучения** — для обучения |
| opencv, numpy, pillow, pypdfium2, pytesseract | см. `requirements.txt` | распознавание |

### Tesseract — два сценария

**1. Только распознавание.** Подойдёт любой Tesseract 5.x из пакетов
(`apt install tesseract-ocr` / `conda install tesseract` / установщик с tesseract-ocr.github.io).
Модель `gost-mixed-long.traineddata` уже в `tessdata/`.

**2. Обучение модели.** Нужна сборка Tesseract **с инструментами LSTM-обучения**:
`tesseract`, `unicharset_extractor`, `combine_lang_model`, `lstmtraining`,
`merge_unicharsets`, `lstmeval`. Стандартные дистрибутивы их **не содержат** —
нужна сборка из исходников:

```bash
# Debian/Ubuntu — зависимости сборки
sudo apt install -y build-essential cmake git pkg-config \
  libboost-dev libcurl4-openssl-dev libfontconfig1-dev libgif-dev \
  libicu-dev libleptonica-dev libpng-dev libtiff-dev libwebp-dev zlib1g-dev

# Tesseract из исходников (5.x)
git clone --depth 1 https://github.com/tesseract-ocr/tesseract.git
cd tesseract
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DENABLE_TRAINING=ON \
         -DCMAKE_INSTALL_PREFIX=$HOME/tess
make -j"$(nproc)"
make install
export PATH=$HOME/tess/bin:$PATH
# либо задайте путь в переменных окружения / параметрах (см. ниже)
```

> Проверка наличия инструментов обучения:
> `command -v lstmtraining combine_lang_model unicharset_extractor`

---

## Установка (распознавание)

```bash
cd DrawingsTesseractOCR

# 1. Виртуальное окружение
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Зависимости
pip install -r requirements.txt

# 3. Tesseract (если ещё нет) — см. выше

# 4. Проверка на примерах
python recognition/recognize.py \
    --input examples/sample_scans_blurred \
    --output /tmp/check
cat /tmp/check/names.txt
```

Ожидаемый результат (прогон на обезличенных сканах): в 11 из 15 файлов код
`ВШЛК.xxxxxx.xxx` распознан точно, наименование близко к исходному.

4 примера из 15 честно показывают ограничения системы на размытых сканах:

- `ВШЛК.685661.043 Э3_Кабель WG.Изм.2.pdf` — зоны штампа не найдены
  (файл занесён в `errors.txt`, выходное имя `EMPTY_ZONE1_EMPTY_ZONE2.pdf`);
- `ВШЛК.433352.001 Э4_Магнитная система.Изм.4.pdf` — префикс `ВШЛК` прочитан
  как `ВШЛХ` (один символ), нормализация кода не срабатывает;
- `ВШЛК.464420.002 Э4_Радиочастотная система.Изм.3.pdf` — из зоны 1 распознан
  только суффикс `Э4`, новое имя формируется без кода;
- `ВШЛК.468166.001 СП_Реконструктор.pdf` — код прочитан с искажениями
  (`вилк46в166001`), наименование распознано (`МРТ 1,5 ТЛ. Реконструктор`).

В остальных файлах возможны единичные ошибки символов в наименовании
(например: `Тл` → `ТЛ`, `электропитания` → `епектропитания`).

### Windows

Возможна и штатная установка без Docker:

- Python 3.10+ — установщик с python.org (при установке отметить
  «Add python.exe to PATH»);
- Tesseract 5.x — установщик с tesseract-ocr.github.io (при установке
  отметить «Add to PATH»; иначе задайте переменную окружения `TESSERACT_CMD`
  с полным путём к `tesseract.exe`);
- виртуальное окружение и зависимости — как выше, активация:
  `.venv\Scripts\activate`.

Если не хочется ничего устанавливать — используйте Docker (ниже).

---

## Docker (любая ОС: Windows, macOS, Linux)

Ничего устанавливать не нужно, кроме Docker (Docker Desktop для
Windows/macOS или Docker Engine с плагином compose для Linux;
на Debian/Ubuntu: `sudo apt install docker.io docker-compose`).

```bash
# 1) Проверка установки на примерах сканов из репозитория
docker compose run --rm check
# результат: папка out-check/ (names.txt, errors.txt, обрезки зон)

# 2) Распознавание своих сканов:
#    положите файлы PDF/JPG/PNG/TIF в папку scans/ и выполните:
docker compose run --rm ocr
# результат: папка out/
```

В образ уже включены готовая модель `tessdata/gost-mixed-long.traineddata`
и примеры сканов. Примечание для Linux: папки результатов `out*/`
создаются контейнером от имени root.

---

## Распознавание папки со сканами

```bash
python recognition/recognize.py --input /путь/к/сканам --output out/
```

Опции:

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--input` | — (обязательно) | Папка со сканами (PDF, JPG, PNG, TIF) |
| `--output` | `output` | Папка результатов |
| `--tessdata` | `tessdata/` (проекта) | Папка с `.traineddata` |
| `--model` | `gost-mixed-long` | Имя модели (без расширения) |
| `--dpi` | `300` | Разрешение рендера PDF |
| `--workers` | `4` | Параллельные процессы |
| `--quiet` | — | Тихий режим |
| `--no-debug` | — | Не сохранять debug-картинки, кропы, JSON, логи |

Переменные окружения:

- `TESSERACT_CMD=/путь/к/бинарнику` — если tesseract не в PATH.

Вывод (в `--output`):

- `names.txt` — по два строки на файл: исходное имя и новое (`Код_Наименование.ext`);
- `errors.txt` — файлы, у которых не распознана зона 1 и/или зона 2;
- `*_results.json` — bbox зон, тексты, confidence, флаг «Спецификация»;
- `debug/*_zones.jpg` — зона 1 (красная) и зона 2 (зелёная) на странице;
- `*_zone1.jpg`, `*_zone2.jpg` — кропы зон;
- `logs/*_geometry.log` — геометрия поиска зон.

### Как это работает

1. PDF рендерится в 300 DPI (pypdfium2), изображение улучшается
   (bilateral-фильтр + sharpening).
2. Deskew по контуру документа + кроп в границы листа.
3. **Детект Спецификации**: СП-листы имеют 15–25+ поперечных линий таблицы
   (порог: ≥13 горизонтальных и ≥4 вертикальных), обычные чертежи — до 10.
4. **Геометрический поиск зон** (по размерам в мм при заданном DPI):
   - зона 1 — 120×15 мм (обозначение);
   - зона 2 — 70×25 мм (наименование).
5. OCR зон — Tesseract LSTM (`--oem 1`, `--psm 3`, модель `gost-mixed-long`).
6. **Нормализация зоны 1** в шаблон `ВШЛК.dddddd.ddd [СУФФИКС]`:
   - поиск префикса `ВШЛК`;
   - 6+3 цифры (с поправкой О→0, З→3, В→8, І→1 в числовой части);
   - суффикс из словаря (`СП СБ ГЧ ВО ПЭ6 ...`), иначе — первые 1–6 символов;
   - если суффикса нет, документ — Спецификация, и код не начинается с `7` —
     добавляется ` СП`.

---

## Обезличивание сканов

`blur_pdfs.py` heavily blur all text in scans except two OCR zones
(zone 1 — обозначение, zone 2 — наименование); зоны детектируются тем же
геометрическим кодом, что и распознавание (`detect_zones_by_geometry` в
`recognition/recognize.py`).

```bash
python blur_pdfs.py \
    --input examples/sample_scans \
    --output examples/sample_scans_blurred \
    --preview examples/sample_scans_blurred/_previews
```

Размытие применяется только к чернильным компонентам, не являющимся длинными
прямыми линиями: геометрия чертежа (линии, рамки, таблицы) сохраняется, текст
становится нечитаемым. Выход: одностраничный растровый PDF на каждый входной
файл, тот же `--dpi`.

---

## Обучение модели

Конвейер (`training/train.py`) повторяет классический пайплайн Tesseract:

```
GT-данные (.tif + .gt.txt + .box [+ .lstmf])
   │  1. tesseract --psm 13 lstm.train        (для каждого образца → .lstmf)
   │  2. unicharset_extractor                 (unicharset)
   │  3. combine_lang_model                   (proto .traineddata + dawgs)
   │  4. lstmtraining                         (обучение, checkpoint)
   └─ 5. lstmtraining --stop_training         (финальный .traineddata)
```

### Данные

- `training/data/ground_truth/` — **44 294 образца** (строки текста,
  отреставрированные шрифтом ГОСТ Тип А): `.tif` (1500×500, ч/б),
  `.gt.txt` (текст), `.box` (координаты символов), `.lstmf` (уже собраны).
- Исходники текстов — `training/wordlists/`: в репозитории публичные
  `words-r.txt` (синтетические), `generated-terms.txt`, `joinedFile.txt`;
  wordlist'ы с реальными кодами и наименованиями (`ВШЛК.txt`, `text.txt`)
  лежат в `_private/` и в репозиторий не входят.

### Запуск обучения (полное)

```bash
source .venv/bin/activate
export TESSERACT_CMD=$HOME/tess/bin/tesseract   # если tesseract не в PATH

python training/train.py \
    --data training/data/ground_truth \
    --langdata training/langdata \
    --model gost-mixed-long \
    --output training/data/models \
    --iterations 10000
```

Опции:

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--data` | — (обязательно) | Папка GT |
| `--langdata` | `training/langdata` | langdata |
| `--model` | `gost-mixed-long` | Имя модели |
| `--output` | `<data>-work` | Папка вывода (checkpoint, traineddata) |
| `--tesseract` | из PATH/`TESSERACT_CMD` | Бинарник tesseract |
| `--samples` | `0` (все) | Ограничить число образцов (быстрая проверка) |
| `--iterations` | `10000` | Макс. итерации `lstmtraining` |
| `--eval-ratio` | `0.10` | Доля eval-выборки |
| `--learning-rate` | `0.002` | Скорость обучения |
| `--target-error-rate` | `0.01` | Ранний стоп при CER < 1% |
| `--norm-mode` | `2` | Режим нормализации unicharset (1/2/3) |
| `--workers` | `4` | Параллельность `lstm.train` |
| `--seed` | `0` | Сид разбиения train/eval |

Результат: `--output/<model>-final.traineddata`.

**Быстрая проверка пайплайна** (несколько минут):

```bash
python training/train.py --data training/data/ground_truth \
    --model gost-smoke --samples 3000 --iterations 30 --output /tmp/tess-smoke
```

### Установить обученную модель

```bash
cp training/data/models/gost-mixed-long-final.traineddata tessdata/gost-mixed-long.traineddata
# дальше — обычное распознавание (раздел выше)
```

### Добавить свои данные / обучить заново

1. Подготовьте текст: по строке на строку (наименования, обозначения,
   любые нужные слова).
2. Сгенерируйте GT:

   ```bash
   python training/generate_data.py \
       --text training/wordlists/words-r.txt \
       --font "fonts/ГОСТ тип А.ttf" \
       --output training/data/generated \
       --count 5000
   ```

3. Переобучите, объединив папки данных (или отдельно и `merge_unicharsets`):

   ```bash
   python training/train.py --data training/data/generated --model gost-new \
       --output training/data/models
   ```

> Данные генерируются шрифтом ГОСТ Тип А (`fonts/`), размер строки
> подбирается автоматически под 1500×500 px — как в оригинальном пайплайне.

---

## Частые проблемы

| Симптом | Причина / решение |
|---|---|
| `tesseract not found` | Установить tesseract или `export TESSERACT_CMD=...` |
| `instrument обучения не найден: lstmtraining` | Tesseract собран без инструментов обучения — пересобрать с исходников (см. выше) |
| `Failed to load unicharset` | Повреждённый/вручную правленный unicharset — пересоздать (удалить файл, перезапустить) |
| `Failed to read ... radical-stroke.txt` | Нет файла в `training/langdata/` — взять из репозитория tesseract langdata |
| `lstmtraining` завис на 1 ядре, лог зациклен на `Can't encode transcription` | В traineddata нет компонента `lstm-recoder` (unicharset собран с нарушенным порядком служебных записей). Удалить каталог вывода и перезапустить `train.py` — он пересоздаёт unicharset и recoder корректно |
| `Error writing recoder!!` / `Code space expanded from original unicharset!!` | Служебные записи unicharset (`NULL`, `Joined`, `\|Broken\|0\|1`) должны стоять на позициях 0/1/2 ровно в этом порядке — иначе `combine_lang_model` не строит recoder. `train.py` это гарантирует сам; при ручной правке unicharset сохранить порядок |
| Зона не найдена | Чертёж нестандартного формата — посмотреть `debug/*_zones.jpg` и `logs/*_geometry.log` |
| Много ошибок в цифрах кода | Использовать полную модель (`tessdata/gost-mixed-long.traineddata`), а не smoke-обучение |
| `Э`/`З`, `О`/`0` путаются | Ожидание для рукописно-печатного шрифта; нормализация уже поправляет О/З/В в числах |

---

## Связь с предыдущей версией

- Эта кодовая база — «чистая» переосмысленная версия проектов
  `DrawingsQwenOCR` (VLM-распознавание) и `tesseractM` (6.py, tesseract-зоны).
- Логика распознавания — та же, что в эталонном `6.py` (параллельные зоны,
  детект СП, нормализация ВШЛК), но с параметризацией путей/модели/DPI.
- Оригиналы с историей версий сохранены локально в `DEV/` (в репозиторий не входят).

---

## Лицензия

Код и материалы проекта распространяются под лицензией
**GNU Affero General Public License v3.0** (AGPL-3.0) — см. [LICENSE](LICENSE).

Copyright (C) 2026 Igor Khalzev

Используемый движок Tesseract распространяется под лицензией Apache-2.0.
