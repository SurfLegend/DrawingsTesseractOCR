#!/usr/bin/env python3
# ============================================================
# train.py — обучение LSTM-модели tesseract по данным GT
#
# Конвейер (аналог Makefile из OCR-D/tesstrain):
#   1. ground-truth: .tif + .gt.txt (+ .box, .lstmf — создаются при отсутствии)
#   2. unicharset_extractor  -> unicharset
#   3. combine_lang_model    -> <model>.traineddata (proto)
#   4. lstmtraining          -> checkpoint
#   5. lstmtraining --stop_training -> финальный .traineddata
#
# Требования:
#   - tesseract 5.x С ИНСТРУМЕНТАМИ ОБУЧЕНИЯ:
#     tesseract, unicharset_extractor, combine_lang_model, lstmtraining,
#     merge_unicharsets  (обычно — сборка из исходников, см. README)
#   - langdata:  <model>.numbers, <model>.punc, <model>.wordlist, Cyrillic.unicharset
#
# Запуск:
#   python train.py --data training/data/ground_truth \
#                   --langdata training/langdata \
#                   --model gost-mixed-long \
#                   --output training/data/models
#
# Быстрая проверка пайплайна (мало данных, мало итераций):
#   python train.py --data training/data/ground_truth --model gost-test \
#                   --samples 200 --iterations 100 --output /tmp/tess-test
#
# Переменные окружения:
#   TESSERACT_CMD — путь к бинарнику tesseract (иногда инструменты лежат рядом)
# ============================================================

import argparse
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

# ============================================================
# ТУРБО-КАРТА: где лежит tesseract и инструменты обучения
# ============================================================

def resolve_tools(tesseract_arg):
    """
    Возвращает dict: {'tesseract': path, 'dir': path, 'tools': {name: path}}.
    Инструменты ищутся рядом с бинарником tesseract и в PATH.
    """
    candidates = []
    if tesseract_arg:
        candidates.append(tesseract_arg if os.path.isdir(tesseract_arg) else None)
        if tesseract_arg and os.path.isfile(tesseract_arg):
            candidates.append(os.path.dirname(tesseract_arg))
    env = os.environ.get('TESSERACT_CMD')
    if env and os.path.isfile(env):
        candidates.append(os.path.dirname(env))
    # PATH
    import shutil as _sh
    which = _sh.which('tesseract')
    if which:
        candidates.append(os.path.dirname(which))

    tesseract_bin = None
    tools_dir = None
    for c in candidates:
        if not c:
            continue
        p = os.path.join(c, 'tesseract') if os.path.isdir(c) else c
        if os.path.isfile(p):
            tesseract_bin = p
            tools_dir = os.path.dirname(p)
            break

    if not tesseract_bin:
        sys.exit("ОШИБКА: tesseract не найден. Укажите --tesseract /путь/к/tesseract "
                 "или задайте TESSERACT_CMD")

    required = ['unicharset_extractor', 'combine_lang_model', 'lstmtraining']
    missing = [t for t in required if not os.path.exists(os.path.join(tools_dir, t))]
    for m in missing:
        if _sh.which(m):
            continue
        sys.exit(f"ОШИБКА: инструмент обучения не найден: {m}\n"
                 f"Нужен tesseract 5.x, собранный С ИНСТРУМЕНТАМИ ОБУЧЕНИЯ (см. README, раздел «Установка tesseract»).")

    return {'tesseract': tesseract_bin, 'dir': tools_dir}


def tool_env(tools):
    """
    Окружение для инструментов tesseract: добавляет LD_LIBRARY_PATH,
    если бинарники собраны в кастомный prefix (нужны .so из prefix).
    """
    env = os.environ.copy()
    d = tools.get('dir', '')
    candidates = []
    for lib in (os.path.join(d, '..', 'lib'),
                os.path.join(d, '..', 'usr', 'lib', 'x86_64-linux-gnu'),
                os.path.join(d, '..', 'usr', 'lib'),
                os.path.join(d, 'lib')):
        if os.path.isdir(lib):
            candidates.append(os.path.abspath(lib))
    if candidates:
        env['LD_LIBRARY_PATH'] = ':'.join(candidates) + ':' + env.get('LD_LIBRARY_PATH', '')
    return env


def run(cmd, tools=None, **kw):
    """subprocess.run с выводом."""
    print(f"  $ {' '.join(str(c) for c in cmd)}", flush=True)
    if tools is not None:
        kw.setdefault('env', tool_env(tools))
    r = subprocess.run([str(c) for c in cmd], **kw)
    if r.returncode != 0:
        sys.exit(f"ОШИБКА: команда завершилась с кодом {r.returncode}: {' '.join(str(c) for c in cmd)}")
    return r

# ============================================================
# ГЕНЕРАЦИЯ .box (если отсутствует) — PIL
# ============================================================

def ensure_boxes(gt_dir, workers):
    """
    Для каждого .gt.txt проверяет наличие .box и .lstmf.
    .box генерируется, если .tif + .gt.txt есть, а .box нет.
    Возвращает список stem'ов с .box.
    """
    stems = []
    for f in sorted(os.listdir(gt_dir)):
        if f.endswith('.gt.txt'):
            stems.append(f[:-len('.gt.txt')])

    need_box = [s for s in stems if not os.path.exists(os.path.join(gt_dir, f'{s}.box'))]
    if need_box:
        print(f"[BOX] Нужно сгенерировать: {len(need_box)} (из {len(stems)} stem'ов)...")
        print("  Внимание: без исходного рендера корректные .box сгенерировать нельзя.")
        print("  Используйте данные, созданные generate_data.py (там .box создаются сразу),")
        print("  или включите в GT-папку файлы .box (как в штатном наборе).")
        sys.exit(1)

    return stems

# ============================================================
# ГЕНЕРАЦИЯ .lstmf (если отсутствует)
# ============================================================

def ensure_lstmf(stems, gt_dir, tools, workers, psm=13):
    """Запускает `tesseract <stem>.tif <stem> --psm 13 lstm.train` для каждого stem'а без .lstmf."""
    need = [s for s in stems if not os.path.exists(os.path.join(gt_dir, f'{s}.lstmf'))]
    if not need:
        print(f"[LSTMF] Все {len(stems)} .lstmf уже есть — пропускаю.")
        return
    print(f"[LSTMF] Создаю {len(need)} .lstmf (psm {psm}, workers {workers})...")

    def worker(stem):
        base = os.path.join(gt_dir, stem)
        subprocess.run(
            [tools['tesseract'], base + '.tif', base, f'--psm {psm}', 'lstm.train'],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            env=tool_env(tools)
        )
        return stem

    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(worker, need):
            done += 1
            if done % 200 == 0:
                print(f"  ...{done}/{len(need)}", flush=True)
    print(f"[LSTMF] Готово: {len(need)} файлов.")

# ============================================================
# СПИСКИ TRAIN/EVAL
# ============================================================

def make_lists(stems, gt_dir, out_dir, ratio_train, seed):
    lstmf = [os.path.join(gt_dir, f'{s}.lstmf') for s in stems]
    random.Random(seed).shuffle(lstmf)
    n_train = int(len(lstmf) * ratio_train)
    train, ev = lstmf[:n_train], lstmf[n_train:]
    if not ev:
        ev = [train[-1]]
    train_path = os.path.join(out_dir, 'list.train')
    eval_path = os.path.join(out_dir, 'list.eval')
    with open(train_path, 'w') as f:
        f.write('\n'.join(train) + '\n')
    with open(eval_path, 'w') as f:
        f.write('\n'.join(ev) + '\n')
    print(f"[LISTS] train: {len(train)}, eval: {len(ev)} (seed {seed})")
    return train_path, eval_path

# ============================================================
# UNICHARSET
# ============================================================

def make_unicharset(stems, gt_dir, out_dir, tools, norm_mode=2):
    out = os.path.join(out_dir, 'unicharset')
    if os.path.exists(out) and not os.environ.get('REBUILD'):
        print(f"[UNICHARSET] Уже есть: {out} (удалите файл, чтобы пересоздать)")
        return out
    gt_files = [os.path.join(gt_dir, f'{s}.gt.txt') for s in stems]
    # unicharset_extractor принимает список файлов аргументами; при большом числе — через xargs-подобную батчинг
    print(f"[UNICHARSET] {len(gt_files)} файлов текста, norm_mode={norm_mode}")
    batch = 2000
    partial = []
    for i in range(0, len(gt_files), batch):
        chunk = gt_files[i:i + batch]
        p = os.path.join(out_dir, f'_unicharset_part{i // batch}.txt')
        r = subprocess.run(
            [tools['dir'] + '/unicharset_extractor', '--output_unicharset', p, '--norm_mode', str(norm_mode)] + chunk,
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            env=tool_env(tools)
        )
        partial.append(p)
    # объединить части: dedupe по имени символа (первый токен), полные строки
    # формат unicharset: 1-я строка — число записей, далее записи
    lines = {}
    order = []
    for p in partial:
        with open(p, encoding='utf-8') as f:
            first = True
            for ln in f:
                ln = ln.rstrip('\n')
                if not ln.strip():
                    continue
                if first:
                    first = False
                    if ln.strip().isdigit():
                        continue  # строка-счётчик
                name = ln.split('\t')[0].split()[0]
                if name not in lines:
                    lines[name] = ln
                    order.append(name)
        os.remove(p)
    # служебные записи — строго в начало, в порядке NULL, Joined, |Broken|0|1.
    # Критично: has_special_codes() требует |Broken| на индексе 2 (UNICHAR_BROKEN);
    # при другом порядке combine_lang_model не может построить recoder
    # ("Code space expanded from original unicharset!!") и traineddata
    # получается без компонента lstm-recoder → lstmtraining не кодирует
    # транскрипции и зацикливается.
    specials = [s for s in ('NULL', 'Joined', '|Broken|0|1') if s in lines]
    order = specials + [n for n in order if n not in specials]
    with open(out, 'w', encoding='utf-8') as f:
        f.write(f'{len(order)}\n')
        for name in order:
            f.write(lines[name] + '\n')
    n = len(order)
    print(f"[UNICHARSET] Готово: {n} символов -> {out}")
    return out

# ============================================================
# PROTO-MODEL (combine_lang_model)
# ============================================================

def make_proto_model(model_name, langdata_dir, unicharset_path, out_dir, tools, norm_mode=2):
    # combine_lang_model кладёт proto в <output_dir>/<lang>/<lang>.traineddata
    proto = os.path.join(out_dir, model_name, f'{model_name}.traineddata')
    os.makedirs(os.path.dirname(proto), exist_ok=True)
    print(f"[PROTO] combine_lang_model -> {proto}")

    def find_file(name, fallback_prefix):
        for cand in (os.path.join(langdata_dir, name),
                     os.path.join(langdata_dir, f'{fallback_prefix}.{name.split(".")[-1] if "." in name else name}')):
            if os.path.exists(cand):
                return cand
        return None

    numbers = find_file(f'{model_name}.numbers', 'rus') or find_file('rus.numbers', 'rus') or find_file('numbers', 'rus')
    puncs = find_file(f'{model_name}.punc', 'rus') or find_file('rus.punc', 'rus') or find_file('punc', 'rus')
    words = find_file(f'{model_name}.wordlist', 'rus') or find_file('rus.wordlist', 'rus') or find_file('wordlist', 'rus')

    missing = [n for n, v in (('numbers', numbers), ('puncs', puncs), ('words', words)) if not v]
    if missing:
        sys.exit(f"ОШИБКА: в langdata не найдены: {', '.join(missing)}\n"
                 f"Ожидается: <model>.numbers / rus.numbers и т.п. в {langdata_dir}")

    radical = os.path.join(langdata_dir, 'radical-stroke.txt')
    if not os.path.exists(radical):
        sys.exit(f"ОШИБКА: не найден {radical} (обязательный файл tesseract langdata)")

    cmd = [
        tools['dir'] + '/combine_lang_model',
        '--input_unicharset', unicharset_path,
        '--script_dir', langdata_dir,
        '--numbers', numbers,
        '--puncs', puncs,
        '--words', words,
        '--output_dir', out_dir,
        '--lang', model_name,
    ]
    run(cmd, tools=tools)
    if not os.path.exists(proto):
        sys.exit(f"ОШИБКА: proto-модель не создана: {proto}")
    print(f"[PROTO] Готово: {proto} ({os.path.getsize(proto) // 1024} KB)")
    return proto

# ============================================================
# ОБУЧЕНИЕ (lstmtraining)
# ============================================================

def train_model(proto, model_name, unicharset_path, train_list, eval_list, out_dir, tools,
                max_iterations, target_error_rate, learning_rate):
    checkpoint = os.path.join(out_dir, 'checkpoints', f'{model_name}')
    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)

    # число символов = первая строка unicharset
    with open(unicharset_path, encoding='utf-8') as f:
        n_chars = int(f.readline().strip())
    net_spec = f'[1,36,0,1 Ct3,3,16 Mp3,3 Lfys48 Lfx96 Lrx96 Lfx192 O1c{n_chars}]'

    print(f"[TRAIN] lstmtraining: {max_iterations} итераций, {n_chars} символов")
    print(f"[TRAIN] net_spec: {net_spec}")
    run([
        tools['dir'] + '/lstmtraining',
        '--debug_interval', '0',
        '--traineddata', proto,
        '--learning_rate', str(learning_rate),
        '--net_spec', net_spec,
        '--model_output', checkpoint,
        '--train_listfile', train_list,
        '--eval_listfile', eval_list,
        '--max_iterations', str(max_iterations),
        '--target_error_rate', str(target_error_rate),
    ], tools=tools)
    # lstmtraining пишет checkpoint как <model_output> + "_checkpoint" (с underscore)
    ckpt_file = f'{checkpoint}_checkpoint'
    print(f"[TRAIN] Checkpoint: {ckpt_file}")
    return ckpt_file

# ============================================================
# ФИНАЛЬНАЯ МОДЕЛЬ
# ============================================================

def finalize(ckpt_file, proto, out_dir, model_name, tools):
    final = os.path.join(out_dir, f'{model_name}-final.traineddata')
    print(f"[FINAL] lstmtraining --stop_training -> {final}")
    run([
        tools['dir'] + '/lstmtraining',
        '--stop_training',
        '--continue_from', ckpt_file,
        '--traineddata', proto,
        '--model_output', final,
    ], tools=tools)
    print(f"[FINAL] Готово: {final} ({os.path.getsize(final) // (1024 * 1024)} MB)")
    return final

# ============================================================
# MAIN
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Обучение LSTM-модели tesseract по ground-truth данным.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--data', required=True, help='Папка ground-truth (.tif/.gt.txt/.box/.lstmf)')
    p.add_argument('--langdata', default=None,
                   help='Папка langdata (numbers/puncs/wordlist/Cyrillic.unicharset). '
                        'По умолчанию: ../langdata рядом со скриптом')
    p.add_argument('--model', default='gost-mixed-long', help='Имя модели')
    p.add_argument('--output', default=None, help='Папка для моделей (по умолчанию: <data>-work)')
    p.add_argument('--tesseract', default=None, help='Путь к bинарнику tesseract или папке с ним')
    p.add_argument('--samples', type=int, default=0, help='Ограничить число GT-образцов (0 = все). Для быстрой проверки.')
    p.add_argument('--iterations', type=int, default=10000, help='Макс. итераций lstmtraining')
    p.add_argument('--eval-ratio', type=float, default=0.10, help='Доля eval-выборки')
    p.add_argument('--learning-rate', type=float, default=0.002, help='Learning rate')
    p.add_argument('--target-error-rate', type=float, default=0.01, help='Стоп при CER ниже')
    p.add_argument('--norm-mode', type=int, default=2, choices=[1, 2, 3], help='norm_mode unicharset_extractor')
    p.add_argument('--workers', type=int, default=4, help='Параллелизм lstm.train')
    p.add_argument('--seed', type=int, default=0, help='Сид шuffling')
    return p.parse_args()


def main():
    args = parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    langdata = args.langdata or os.path.join(root, 'langdata')
    out_dir = args.output or os.path.join(os.path.dirname(os.path.abspath(args.data)), 'work')
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isdir(args.data):
        sys.exit(f"ОШИБКА: GT-папка не найдена: {args.data}")
    if not os.path.isdir(langdata):
        sys.exit(f"ОШИБКА: langdata не найдена: {langdata}")

    print("=" * 60)
    print("ОБУЧЕНИЕ LSTM-МОДЕЛИ TESSERACT")
    print("=" * 60)
    print(f"GT:       {args.data}")
    print(f"Langdata: {langdata}")
    print(f"Модель:   {args.model}")
    print(f"Вывод:    {out_dir}")

    tools = resolve_tools(args.tesseract)
    print(f"Tesseract: {tools['tesseract']}")

    # 1. GT
    gt_dir = args.data
    if args.samples > 0:
        # подпапка с ограниченным числом образцов
        sub = os.path.join(out_dir, f'_subset{args.samples}')
        os.makedirs(sub, exist_ok=True)
        gt_files = sorted(f for f in os.listdir(gt_dir) if f.endswith('.gt.txt'))[:args.samples]
        for f in gt_files:
            stem = f[:-len('.gt.txt')]
            for ext in ('.gt.txt', '.tif', '.box', '.lstmf'):
                src = os.path.join(gt_dir, stem + ext)
                dst = os.path.join(sub, stem + ext)
                if os.path.exists(src) and not os.path.exists(dst):
                    shutil.copy2(src, dst)
        gt_dir = sub
        print(f"[GT] Подвыборка: {len(gt_files)} образцов -> {gt_dir}")

    stems = ensure_boxes(gt_dir, args.workers)
    print(f"[GT] Образцов с .box: {len(stems)}")

    # 2. lstm.f
    ensure_lstmf(stems, gt_dir, tools, args.workers)

    # 3. lists
    train_list, eval_list = make_lists(stems, gt_dir, out_dir, 1 - args.eval_ratio, args.seed)

    # 4. unicharset
    unicharset = make_unicharset(stems, gt_dir, out_dir, tools, args.norm_mode)

    # 5. proto
    proto = make_proto_model(args.model, langdata, unicharset, out_dir, tools, args.norm_mode)

    # 6. train
    checkpoint = train_model(proto, args.model, unicharset, train_list, eval_list, out_dir, tools,
                             args.iterations, args.target_error_rate, args.learning_rate)

    # 7. final
    final = finalize(checkpoint, proto, out_dir, args.model, tools)

    print("\n" + "=" * 60)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 60)
    print(f"Финальная модель: {final}")
    print("Для распознавания скопируйте её в tessdata/ и переименуйте в <model>.traineddata,")
    print(f"напр.:  cp {final} tessdata/{args.model}.traineddata")
    print("=" * 60)


if __name__ == '__main__':
    main()
