#!/usr/bin/env python3
# ============================================================
# generate_data.py — генерация ground-truth данных для обучения
#
# Для каждой строки из входного текстового файла создаёт:
#   <stem>.tif    — рендер строки (1500x500, ч/б, шрифт ГОСТ Тип А)
#   <stem>.gt.txt — текст строки
#   <stem>.box    — box-файл tesseract (char x1 y1 x2 y2 0)
#
# Запуск:
#   python generate_data.py \
#       --text training/wordlists/words-r.txt \
#       --font fonts/ГОСТ\ тип\ А.ttf \
#       --output training/data/generated \
#       --count 5000
#
# После генерации обучите модель:
#   python training/train.py --data training/data/generated --model gost-new
# ============================================================

import argparse
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Параметры рендера (совместимы с text2image из оригинального пайплайна)
XSIZE = 1500
YSIZE = 500
MARGIN = 100          # левый/правый отступ
LINE_CENTER_Y = YSIZE // 2 + 30  # немного ниже центра (как в образцах)
MIN_FONT_SIZE = 12
MAX_FONT_SIZE = 120


def pick_font_size(text, font_path, max_width):
    """Подбирает размер шрифта так, чтобы строка влезла в max_width."""
    size = MAX_FONT_SIZE
    while size > MIN_FONT_SIZE:
        try:
            font = ImageFont.truetype(font_path, size)
        except Exception:
            return None, None
        w = font.getlength(text)
        if w <= max_width:
            return font, size
        size = int(size * 0.92)
    return None, None


def render_line(text, font_path, out_base):
    """Рендерит строку, пишет .tif/.gt.txt/.box. Возвращает True при успехе."""
    font, size = pick_font_size(text, font_path, XSIZE - 2 * MARGIN)
    if font is None:
        return False

    img = Image.new('L', (XSIZE, YSIZE), 255)
    draw = ImageDraw.Draw(img)

    # Метрики
    ascent, descent = font.getmetrics()
    baseline_y = LINE_CENTER_Y + ascent // 2

    # Стартовое x (центрирование)
    total_w = font.getlength(text)
    x = MARGIN + (XSIZE - 2 * MARGIN - total_w) / 2.0

    box_lines = []
    cx = x
    for ch in text:
        if ch == ' ':
            cx += font.getlength(' ')
            continue
        adv = font.getlength(ch)
        x1 = int(cx)
        x2 = int(cx + adv)
        y1 = int(baseline_y - ascent)
        y2 = int(baseline_y + descent)
        box_lines.append(f"{ch} {x1} {y1} {x2} {y2} 0")
        cx += adv

    # Отрисовка (одна строка, по центру)
    draw.text((x, baseline_y - ascent), text, font=font, fill=0, anchor=None)

    # Сохраняем
    img.save(out_base + '.tif')
    with open(out_base + '.gt.txt', 'w', encoding='utf-8') as f:
        f.write(text)
    with open(out_base + '.box', 'w', encoding='utf-8') as f:
        f.write('\n'.join(box_lines) + '\n')
    return True


def worker(args):
    idx, text, font_path, out_dir = args
    out_base = os.path.join(out_dir, f'gen_{idx}')
    ok = render_line(text, font_path, out_base)
    if not ok:
        # удаляем мусор
        for ext in ('.tif', '.gt.txt', '.box'):
            try:
                os.remove(out_base + ext)
            except OSError:
                pass
    return ok


def main():
    p = argparse.ArgumentParser(
        description="Генерация GT-данных (.tif/.box/.gt.txt) для обучения tesseract.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--text', required=True, help='Текстовый файл со строками (по одной на строку)')
    p.add_argument('--font', default=None,
                   help='Шрифт .ttf/.otf (по умолчанию: ../fonts/ГОСТ тип А.ttf)')
    p.add_argument('--output', required=True, help='Папка для GT-данных')
    p.add_argument('--count', type=int, default=5000, help='Число строк (0 = все)')
    p.add_argument('--workers', type=int, default=4, help='Параллельные процессы')
    p.add_argument('--seed', type=int, default=42, help='Сид выборки')
    args = p.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    font = args.font or os.path.join(root, '..', 'fonts', 'ГОСТ тип А.ttf')
    if not os.path.isfile(font):
        sys.exit(f"ОШИБКА: шрифт не найден: {font}")
    if not os.path.isfile(args.text):
        sys.exit(f"ОШИБКА: текстовый файл не найден: {args.text}")

    with open(args.text, encoding='utf-8') as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    if args.count > 0:
        random.Random(args.seed).shuffle(lines)
        lines = lines[:args.count]
    if not lines:
        sys.exit("ОШИБКА: пустой список строк")

    os.makedirs(args.output, exist_ok=True)

    # Пропускаем уже сгенерированные
    existing = {f[:-len('.gt.txt')] for f in os.listdir(args.output) if f.endswith('.gt.txt')}
    existing_ids = {int(n.split('_')[1]) for n in existing if n.startswith('gen_')}

    tasks = []
    for i, ln in enumerate(lines):
        if i in existing_ids:
            continue
        tasks.append((i, ln, font, args.output))

    print(f"Строк в файле: {len(lines)}, генерировать: {len(tasks)}, уже есть: {len(lines) - len(tasks)}")
    if not tasks:
        print("Все строки уже сгенерированы. Готово.")
        return

    ok = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(worker, tasks):
            if r:
                ok += 1

    print(f"Готово: {ok} образцов в {args.output}")
    print("Дальше:  python training/train.py --data " + args.output + " --model gost-new")


if __name__ == '__main__':
    main()
