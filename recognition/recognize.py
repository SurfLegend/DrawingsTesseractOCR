#!/usr/bin/env python3
# ============================================================
# recognize.py — распознавание папки со сканами чертежей
#
# Конвейер (по 6.py, эталонная версия):
#   PDF/изображение (300 DPI)
#     -> улучшение (bilateral + sharpening)
#     -> deskew + кроп контура документа
#     -> детект Спецификации (геометрия линий)
#     -> поиск зон геометрией (zone1 120x15 мм — обозначение,
#        zone2 70x25 мм — наименование)
#     -> OCR tesseract (LSTM, модель gost-mixed-long)
#     -> нормализация ВШЛК.dddddd.ddd [СУФФИКС]
#     -> names.txt / errors.txt / *_results.json / debug
#
# Запуск:
#   python recognize.py --input /путь/к/сканам --output out/
#   python recognize.py --input scans --model gost-mixed-long --dpi 300 --workers 8
#
# Переменные окружения:
#   TESSERACT_CMD  — путь к бинарнику tesseract (по умолчанию ищется в PATH)
# ============================================================

import argparse
import io
import json
import os
import re
import sys
import shutil
from datetime import datetime
from threading import Lock

import numpy as np
import cv2
from PIL import Image
import pytesseract
import pypdfium2 as pdfium
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

Image.MAX_IMAGE_PIXELS = None

# ============================================================
# ГЛОБАЛЬНАЯ КОНФИГУРАЦИЯ (заполняется из аргументов в main)
# ============================================================
CONFIG = {
    'INPUT_DIR': None,
    'OUTPUT_DIR': None,
    'DEBUG_DIR': None,
    'LOG_DIR': None,
    'DPI': 300,
    'TESSDATA_DIR': None,
    'MODEL': 'gost-mixed-long',
    'MAX_WORKERS': 4,
    'ENABLE_VERBOSE_LOGGING': True,
    'LOGGING': {
        'console_preprocessing': True,
        'console_detection': True,
        'console_ocr': True,
        'console_normalization': True,
        'console_file_progress': True,
        'save_debug_images': True,
        'save_zone_crops': True,
        'save_json_results': True,
        'save_geometry_logs': True,
    },
}

DEBUG_DIR = None
LOG_DIR = None
OUTPUT_DIR = None

file_lock = Lock()
console_lock = Lock()

# ============================================================
# ЛОГИРОВАНИЕ
# ============================================================

def log_print(message, category='general'):
    """Условный print по настройкам логирования."""
    if not CONFIG['ENABLE_VERBOSE_LOGGING']:
        return
    category_map = {
        'preprocessing': 'console_preprocessing',
        'detection': 'console_detection',
        'ocr': 'console_ocr',
        'normalization': 'console_normalization',
        'file_progress': 'console_file_progress',
        'general': True,
    }
    should_print = category_map.get(category, True)
    if should_print is True or (isinstance(should_print, str) and CONFIG['LOGGING'].get(should_print, True)):
        print(message, flush=True)


class LogBuffer:
    """Захват print'ов на время обработки одного файла."""
    def __init__(self):
        self.buffer = []

    def write(self, message):
        self.buffer.append(str(message))

    def get_log(self):
        return ''.join(self.buffer)

    def flush(self):
        pass

# ============================================================
# ПРЕПРОЦЕССИРОВАНИЕ (DESKW + КРОП)
# ============================================================

def preprocess_image(image: Image.Image) -> Image.Image:
    log_print("[PREPROCESS] Grayscale + document contour", 'preprocessing')
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        log_print("[PREPROCESS] No contours found, skipping", 'preprocessing')
        return image

    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    angle = rect[-1]

    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90

    if abs(angle) > 0.5:
        log_print(f"[PREPROCESS] Deskew by {angle:.2f}°", 'preprocessing')
        (h, w) = gray.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        largest = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(largest)
    margin = 10
    log_print(f"[PREPROCESS] Crop x={x}, y={y}, w={w}, h={h}", 'preprocessing')

    cropped = img[
        max(0, y - margin):y + h + margin,
        max(0, x - margin):x + w + margin
    ]
    return Image.fromarray(cropped)

# ============================================================
# ДЕТЕКТ СПЕЦИФИКАЦИИ (ЧИСТАЯ ГЕОМЕТРИЯ)
# ============================================================

def is_specification(image_pil):
    """
    СП-листы: плотные таблицы (15-25+ горизонтальных линий).
    Обычные чертежи: 5-10 линий максимум. Порог 13 отделяет надёжно.
    """
    log_print("[SPEC-DETECT] Start", 'detection')
    img = np.array(image_pil)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 5
    )

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 25, 1))
    horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
    horizontal_projection = np.sum(horizontal_lines, axis=1)
    threshold = w * 0.25 * 255
    significant_h_lines = np.sum(horizontal_projection > threshold)

    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 25))
    vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=1)
    vertical_projection = np.sum(vertical_lines, axis=0)
    v_threshold = h * 0.20 * 255
    significant_v_lines = np.sum(vertical_projection > v_threshold)

    log_print(f"[SPEC-DETECT] H-lines: {significant_h_lines}, V-lines: {significant_v_lines}", 'detection')

    is_spec = significant_h_lines >= 13 and significant_v_lines >= 4
    log_print(f"[SPEC-DETECT] {'✓ Спецификация' if is_spec else '✗ не Спецификация'}", 'detection')
    return is_spec

# ============================================================
# ГЕОМЕТРИЧЕСКИЙ ПОИСК ЗОН
# ============================================================

def detect_zones_by_geometry(image_pil, log_path, debug_path):
    log_print("[DETECTION] Geometry-based zone detection", 'detection')

    DPI = CONFIG['DPI']

    def mm_to_px(mm):
        return mm * DPI / 25.4

    TARGETS = {
        "zone1": (mm_to_px(120), mm_to_px(15)),   # обозначение
        "zone2": (mm_to_px(70), mm_to_px(25)),     # наименование
    }

    SIZE_TOL = 0.30
    MIN_AREA = 10_000

    img = np.array(image_pil)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 10
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    log_print(f"[DETECTION] Contours: {len(contours)}", 'detection')

    candidates = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= MIN_AREA:
            candidates.append((x, y, w, h))
    log_print(f"[DETECTION] Candidates: {len(candidates)}", 'detection')

    def score(w, h, tw, th):
        return abs(w - tw) / tw + abs(h - th) / th + abs((w / h) - (tw / th))

    results = {}

    write_logs = CONFIG['LOGGING']['save_geometry_logs']
    if write_logs:
        with open(log_path, "w") as log:
            log.write(f"Geometry detection log {datetime.now()}\n")
            for name, (tw, th) in TARGETS.items():
                best = None
                best_score = float("inf")
                log_print(f"[DETECTION] {name}: target {tw:.0f}x{th:.0f} px", 'detection')
                for x, y, w, h in candidates:
                    if not (tw * (1 - SIZE_TOL) <= w <= tw * (1 + SIZE_TOL)):
                        continue
                    if not (th * (1 - SIZE_TOL) <= h <= th * (1 + SIZE_TOL)):
                        continue
                    s = score(w, h, tw, th)
                    if s < best_score:
                        best_score = s
                        best = (x, y, w, h, s)
                if best:
                    log.write(f"{name}: FOUND x={best[0]} y={best[1]} w={best[2]} h={best[3]} score={best[4]:.4f}\n")
                    log_print(f"[DETECTION] {name} FOUND {best[:4]} score={best[4]:.4f}", 'detection')
                    results[name] = best[:4]
                else:
                    log.write(f"{name}: NOT FOUND\n")
                    log_print(f"[DETECTION] {name} NOT FOUND", 'detection')
                    results[name] = None
    else:
        for name, (tw, th) in TARGETS.items():
            best = None
            best_score = float("inf")
            for x, y, w, h in candidates:
                if not (tw * (1 - SIZE_TOL) <= w <= tw * (1 + SIZE_TOL)):
                    continue
                if not (th * (1 - SIZE_TOL) <= h <= th * (1 + SIZE_TOL)):
                    continue
                s = score(w, h, tw, th)
                if s < best_score:
                    best_score = s
                    best = (x, y, w, h, s)
            results[name] = best[:4] if best else None

    if CONFIG['LOGGING']['save_debug_images']:
        dbg = img.copy()
        for name, box in results.items():
            if box:
                x, y, w, h = box
                color = (255, 0, 0) if name == "zone1" else (0, 255, 0)
                cv2.rectangle(dbg, (x, y), (x + w, y + h), color, 3)
                cv2.putText(dbg, name.upper(), (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imwrite(debug_path, cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))

    return results["zone1"], results["zone2"]

# ============================================================
# OCR
# ============================================================

def ocr_from_bbox(image, bbox, psm=3, whitelist=None):
    if bbox is None:
        log_print("[OCR] Empty bbox, skipping", 'ocr')
        return {"texts": [], "scores": [], "image": Image.new("RGB", (100, 50), "white")}

    x, y, w, h = bbox
    crop = image.crop((x, y, x + w, y + h))
    log_print(f"[OCR] Region x={x} y={y} w={w} h={h}", 'ocr')

    config = f'--tessdata-dir {CONFIG["TESSDATA_DIR"]} --oem 1 -l {CONFIG["MODEL"]} --psm {psm}'
    if whitelist:
        config += f' -c tessedit_char_whitelist={whitelist}'

    data = pytesseract.image_to_data(crop, config=config, output_type=pytesseract.Output.DICT)

    texts, scores = [], []
    for t, c in zip(data['text'], data['conf']):
        if int(c) > 0 and t.strip():
            texts.append(t.strip())
            scores.append(float(c))

    log_print(f"[OCR] {len(texts)} text elements", 'ocr')
    return {"texts": texts, "scores": scores, "image": crop}

# ============================================================
# НОРМАЛИЗАЦИЯ ЗОНЫ 1 (ОБОЗНАЧЕНИЕ)
# ============================================================

VALID_SUFFIXES = {
    'СП', 'Э4', 'СБ', 'ГЧ', 'ВО', 'ПЭ6', 'Э3', 'ПЭ4', 'Г3', 'Г4',
    'Е1', 'Д2', 'Э2', 'ПС', 'ПМ+ЛУ', 'П5', 'МЧ', 'С2', 'П4', 'П3',
    'Д1', 'Э5', 'ВП', 'Э6', 'П2', 'ТУ', 'ПЗ', 'Г2', 'Г5', 'ТЭ4',
    'ПЭ5', 'ПМ'
}


def normalize_zone1_text(raw_texts, is_spec=False):
    """
    Нормализует OCR-вывод в шаблон: ВШЛК.dddddd.ddd [СУФФИКС].
    Если is_spec=True и суффикс не найден, а код не начинается с 7 — добавляет «СП».
    Возвращает None, если шаблон не распознан.
    """
    if not raw_texts:
        log_print("[NORMALIZE] No text", 'normalization')
        return None

    joined = ' '.join(raw_texts)
    log_print(f"[NORMALIZE] Raw: '{joined}'", 'normalization')

    working = joined.upper()

    if 'ВШЛК' not in working:
        log_print(f"[NORMALIZE] 'ВШЛК' not found in: '{working}'", 'normalization')
        return None

    vsh_idx = working.find('ВШЛК')
    after_vsh = working[vsh_idx + 4:]

    # Убираем разделители
    cleaned = after_vsh.replace(' ', '').replace(',', '').replace('-', '').replace('.', '')
    log_print(f"[NORMALIZE] Cleaned: '{cleaned}'", 'normalization')

    if len(cleaned) < 9:
        log_print(f"[NORMALIZE] Too short: '{cleaned}'", 'normalization')
        return None

    numeric_part = cleaned[:9]
    suffix_part = cleaned[9:].strip()

    # Поправка кириллица/цифры ТОЛЬКО в числовой части
    cyrillic_to_digit = {'О': '0', 'З': '3', 'В': '8', 'І': '1'}
    for cyr, dig in cyrillic_to_digit.items():
        numeric_part = numeric_part.replace(cyr, dig)

    if not re.match(r'^\d{9}$', numeric_part):
        log_print(f"[NORMALIZE] Not 9 digits: '{numeric_part}'", 'normalization')
        return None

    d6 = numeric_part[:6]
    d3 = numeric_part[6:9]

    # Валидация суффикса
    suffix_cleaned = ''
    if suffix_part:
        if suffix_part in VALID_SUFFIXES:
            suffix_cleaned = suffix_part
        else:
            for valid_code in VALID_SUFFIXES:
                if suffix_part.startswith(valid_code):
                    suffix_cleaned = valid_code
                    break
            if not suffix_cleaned:
                suffix_match = re.match(r'^([А-ЯA-Z0-9+]{1,6})', suffix_part)
                if suffix_match:
                    suffix_cleaned = suffix_match.group(1)
        log_print(f"[NORMALIZE] Suffix: '{suffix_cleaned}'", 'normalization')

    result = f"ВШЛК.{d6}.{d3}"

    code_starts_with_7 = d6[0] == '7'
    if suffix_cleaned:
        result += f" {suffix_cleaned}"
    elif is_spec and not code_starts_with_7:
        result += " СП"

    log_print(f"[NORMALIZE] Final: '{result}'", 'normalization')
    return result

# ============================================================
# ИМЯ ФАЙЛА + ЛОГИ
# ============================================================

def sanitize_filename(text):
    allowed = ' ._-,'
    return ''.join(c if c.isalnum() or c in allowed else '_' for c in text)


def generate_new_filename(original_filename, zone1_texts, zone2_texts):
    base, ext = os.path.splitext(original_filename)
    z1 = sanitize_filename(' '.join(zone1_texts) or 'EMPTY_ZONE1')
    z2 = sanitize_filename(' '.join(zone2_texts) or 'EMPTY_ZONE2')
    return f"{z1}_{z2}{ext}"


def log_new_filename(original_filename, new_filename):
    path = os.path.join(OUTPUT_DIR, "names.txt")
    with file_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(original_filename + "\n")
            f.write(new_filename + "\n")
            f.write("\n")
    log_print(f"[NAMES] {original_filename} -> {new_filename}", 'general')


def check_and_log_errors(file_path, zone1_texts, zone2_texts):
    errors = []
    if not zone1_texts:
        errors.append("Zone1 empty")
    if not zone2_texts:
        errors.append("Zone2 empty")
    if errors:
        path = os.path.join(OUTPUT_DIR, "errors.txt")
        with file_lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"{os.path.basename(file_path)}\n")
                for e in errors:
                    f.write(f"  {e}\n")
                f.write("-" * 40 + "\n")
        log_print(f"[ERRORS] {len(errors)} error(s)", 'general')

# ============================================================
# ОБРАБОТКА ОДНОГО ФАЙЛА
# ============================================================

def process_file(file_path):
    log_buffer = LogBuffer()
    original_stdout = sys.stdout
    sys.stdout = log_buffer

    base = os.path.splitext(os.path.basename(file_path))[0]
    success = False

    try:
        log_print("\n" + "=" * 60, 'file_progress')
        log_print(f"PROCESSING: {file_path}", 'file_progress')
        log_print("=" * 60, 'file_progress')

        with open(file_path, 'rb') as f:
            content = f.read()

        if file_path.lower().endswith('.pdf'):
            log_print("[LOAD] PDF -> image (pypdfium2)", 'file_progress')
            pdf = pdfium.PdfDocument(content)
            page = pdf[0]
            scale = CONFIG['DPI'] / 72.0
            bitmap = page.render(scale=scale)
            pil_image = bitmap.to_pil()

            image_array = np.array(pil_image.convert("RGB"))
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            denoised = cv2.bilateralFilter(gray, 5, 50, 50)
            gaussian = cv2.GaussianBlur(denoised, (0, 0), 2.0)
            sharpened = cv2.addWeighted(denoised, 1.5, gaussian, -0.5, 0)
            image = Image.fromarray(cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB))

            page.close()
            pdf.close()
        else:
            log_print("[LOAD] Image file", 'file_progress')
            image = Image.open(io.BytesIO(content)).convert("RGB")

        image = preprocess_image(image)
        is_spec = is_specification(image)

        log_path = os.path.join(LOG_DIR, f"{base}_geometry.log")
        debug_path = os.path.join(DEBUG_DIR, f"{base}_zones.jpg")

        zone1_bbox, zone2_bbox = detect_zones_by_geometry(image, log_path, debug_path)

        z1 = ocr_from_bbox(image, zone1_bbox, psm=3)
        normalized_zone1 = normalize_zone1_text(z1["texts"], is_spec=is_spec)
        if normalized_zone1:
            z1["texts"] = [normalized_zone1]
        else:
            log_print("[ZONE1] Pattern not recognized, keeping raw OCR", 'normalization')

        z2 = ocr_from_bbox(image, zone2_bbox)

        if CONFIG['LOGGING']['save_zone_crops']:
            z1['image'].save(os.path.join(OUTPUT_DIR, f"{base}_zone1.jpg"))
            z2['image'].save(os.path.join(OUTPUT_DIR, f"{base}_zone2.jpg"))

        results = {
            "zone1": {"bbox": zone1_bbox, "texts": z1['texts'], "scores": z1['scores']},
            "zone2": {"bbox": zone2_bbox, "texts": z2['texts'], "scores": z2['scores']},
            "is_specification": bool(is_spec)
        }

        if CONFIG['LOGGING']['save_json_results']:
            with open(os.path.join(OUTPUT_DIR, f"{base}_results.json"), "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

        new_name = generate_new_filename(os.path.basename(file_path), z1['texts'], z2['texts'])
        log_new_filename(os.path.basename(file_path), new_name)
        check_and_log_errors(file_path, z1['texts'], z2['texts'])

        success = True

    except Exception as e:
        print(f"[FATAL] {file_path}: {e}")
        import traceback
        traceback.print_exc()

    finally:
        sys.stdout = original_stdout
        if CONFIG['ENABLE_VERBOSE_LOGGING']:
            with console_lock:
                print(log_buffer.get_log(), end='')

    return success

# ============================================================
# MAIN
# ============================================================

def _init_worker(config, output_dir, debug_dir, log_dir, tess_cmd):
    # Настройка рабочего процесса: CONFIG и каталоги передаются явно,
    # чтобы распознавание работало при любом методе создания процессов
    # (fork в Linux/macOS и spawn в Windows, где модуль в дочернем
    # процессе переимпортируется и глобальные переменные не наследуются)
    global OUTPUT_DIR, DEBUG_DIR, LOG_DIR
    CONFIG.update(config)
    OUTPUT_DIR = output_dir
    DEBUG_DIR = debug_dir
    LOG_DIR = log_dir
    pytesseract.pytesseract.tesseract_cmd = tess_cmd


def resolve_tesseract():
    """Ищет бинарник tesseract: TESSERACT_CMD -> PATH."""
    cmd = os.environ.get('TESSERACT_CMD')
    if cmd and os.path.exists(cmd):
        return cmd
    found = shutil.which('tesseract')
    if found:
        return found
    sys.exit("ОШИБКА: tesseract не найден. Установите tesseract 5.x или задайте TESSERACT_CMD=/путь/к/tesseract")


def parse_args():
    default_tessdata = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tessdata')
    p = argparse.ArgumentParser(
        description="Распознавание папки со сканами чертежей (tesseract + ГОСТ-модель).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--input', required=True, help='Папка со сканами (PDF, JPG, PNG, TIF)')
    p.add_argument('--output', default='output', help='Папка для результатов')
    p.add_argument('--tessdata', default=default_tessdata, help='Папка с .traineddata (tessdata)')
    p.add_argument('--model', default='gost-mixed-long', help='Имя модели (без расшир.)')
    p.add_argument('--dpi', type=int, default=300, help='DPI рендера PDF')
    p.add_argument('--workers', type=int, default=4, help='Число параллельных процессов')
    p.add_argument('--quiet', action='store_true', help='Тихий режим (без подробного лога)')
    p.add_argument('--no-debug', action='store_true', help='Не сохранять debug-изображения и кропы зон')
    return p.parse_args()


def main():
    import time
    args = parse_args()

    global DEBUG_DIR, LOG_DIR, OUTPUT_DIR

    tess_cmd = resolve_tesseract()
    pytesseract.pytesseract.tesseract_cmd = tess_cmd

    CONFIG['INPUT_DIR'] = args.input
    CONFIG['OUTPUT_DIR'] = args.output
    CONFIG['DPI'] = args.dpi
    CONFIG['TESSDATA_DIR'] = os.path.abspath(args.tessdata)
    CONFIG['MODEL'] = args.model
    CONFIG['MAX_WORKERS'] = max(1, args.workers)
    CONFIG['ENABLE_VERBOSE_LOGGING'] = not args.quiet

    if args.no_debug:
        for k in ('save_debug_images', 'save_zone_crops', 'save_json_results', 'save_geometry_logs'):
            CONFIG['LOGGING'][k] = False

    OUTPUT_DIR = os.path.abspath(args.output)
    DEBUG_DIR = os.path.join(OUTPUT_DIR, "debug")
    LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

    if not os.path.isdir(args.input):
        sys.exit(f"ОШИБКА: папка ввода не найдена: {args.input}")
    if not os.path.isdir(CONFIG['TESSDATA_DIR']):
        sys.exit(f"ОШИБКА: tessdata не найдена: {CONFIG['TESSDATA_DIR']}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if CONFIG['LOGGING']['save_debug_images']:
        os.makedirs(DEBUG_DIR, exist_ok=True)
    if CONFIG['LOGGING']['save_geometry_logs']:
        os.makedirs(LOG_DIR, exist_ok=True)

    # Проверка модели
    model_file = os.path.join(CONFIG['TESSDATA_DIR'], f"{CONFIG['MODEL']}.traineddata")
    if not os.path.exists(model_file):
        sys.exit(f"ОШИБКА: модель не найдена: {model_file}\n"
                 f"Доступно: " + ', '.join(f for f in os.listdir(CONFIG['TESSDATA_DIR']) if f.endswith('.traineddata')))

    with open(os.path.join(OUTPUT_DIR, "errors.txt"), "w") as f:
        f.write("# Errors log\n")
    with open(os.path.join(OUTPUT_DIR, "names.txt"), "w") as f:
        f.write("# Generated filenames\n")

    file_paths = [
        os.path.join(args.input, f)
        for f in sorted(os.listdir(args.input))
        if os.path.isfile(os.path.join(args.input, f))
        and f.lower().endswith(('.pdf', '.jpg', '.jpeg', '.png', '.tif', '.tiff'))
    ]
    total_files = len(file_paths)
    if total_files == 0:
        sys.exit(f"ОШИБКА: в {args.input} нет файлов PDF/JPG/PNG/TIF")

    print(f"\n{'=' * 60}")
    print("РАСПОЗНАВАНИЕ СКАНОВ ЧЕРТЕЖЕЙ")
    print(f"{'=' * 60}")
    print(f"Вход:      {args.input} ({total_files} файлов)")
    print(f"Выход:     {OUTPUT_DIR}")
    print(f"Модель:    {CONFIG['MODEL']}  ({CONFIG['TESSDATA_DIR']})")
    print(f"Tesseract: {tess_cmd}")
    print(f"DPI:       {args.dpi}")
    print(f"Workers:   {CONFIG['MAX_WORKERS']}")
    print(f"{'=' * 60}\n")

    start_time = time.time()
    with ProcessPoolExecutor(
        max_workers=CONFIG['MAX_WORKERS'],
        initializer=_init_worker,
        initargs=(dict(CONFIG), OUTPUT_DIR, DEBUG_DIR, LOG_DIR, tess_cmd),
    ) as executor:
        results = list(executor.map(process_file, file_paths))

    successful = sum(results)
    failed = total_files - successful
    elapsed = time.time() - start_time

    print(f"\n{'=' * 60}")
    print("Готово")
    print(f"{'=' * 60}")
    print(f"Всего:     {total_files}")
    print(f"Успешно:   {successful}")
    print(f"Ошибки:    {failed}")
    print(f"Время:     {elapsed:.1f} c")
    if total_files:
        print(f"Среднее: {elapsed / total_files:.1f} c/файл")
    print(f"Имена:     {os.path.join(OUTPUT_DIR, 'names.txt')}")
    print(f"Ошибки:    {os.path.join(OUTPUT_DIR, 'errors.txt')}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
