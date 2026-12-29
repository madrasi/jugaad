"""Time PaddleOCR-VL with and without drafts on a folder of crops.

Expects FOLDER/ocr, FOLDER/table and FOLDER/formula, each with NAME.png and its draft in NAME.txt.

    python compare.py FOLDER [--trust 0.1] [--out results.json]
"""
import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import time

from PIL import Image

from paddle import TASKS, Paddle

MODES = ('alone', 'exact', 'trust')


def measure(region, draft, trust, max_tokens):
    settings = {'alone': ('', None), 'exact': (draft, None), 'trust': (draft, trust)}
    results = {}
    for mode in MODES:
        started = time.perf_counter()
        text, reading = region.read(*settings[mode], max_tokens)
        seconds = time.perf_counter() - started
        plain = results['alone']['text'] if results else text
        results[mode] = {
            'text': text, 'tokens': len(reading.tokens), 'calls': reading.calls,
            'finished': reading.finished, 'seconds': seconds, 'same': text == plain,
            'alike': SequenceMatcher(None, plain, text, autojunk=False).ratio(),
        }
    return results


def report(device, rows):
    print(f'\n{device}, decoding time in seconds (the image is extra and the same for all three)')
    print(f"{'task':8}{'mode':8}{'regions':>8}{'image':>8}{'calls':>8}{'seconds':>9}"
          f"{'faster':>8}{'same text':>11}{'alike':>8}")
    for task in TASKS:
        group = [r for r in rows if r['task'] == task]
        if not group:
            continue
        image = sum(r['image'] for r in group)
        plain = sum(r['alone']['seconds'] for r in group)
        for mode in MODES:
            calls, seconds, same, alike = (
                sum(r[mode][key] for r in group) for key in ('calls', 'seconds', 'same', 'alike'))
            print(f'{task:8}{mode:8}{len(group):>8}{image:>8.1f}{calls:>8}{seconds:>9.1f}'
                  f'{plain / seconds:>7.1f}x{same:>11}{alike / len(group):>8.2%}')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--trust', type=float, default=.1)
    parser.add_argument('--max-tokens', type=int, default=1500)
    parser.add_argument('--part', type=int, default=0,
                        help='with --parts N, run every Nth crop from this one')
    parser.add_argument('--parts', type=int, default=1)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', help='cuda, mps or cpu (default: best available)')
    args = parser.parse_args()
    if not 0 < args.trust <= 1:
        parser.error('--trust must be above 0 and at most 1')
    crops = [(task, path) for task in TASKS
             for path in sorted((args.folder / task).glob('*.png'))[args.part::args.parts]]
    if not crops:
        parser.error(f'no crops in {args.folder}')

    paddle = Paddle(device=args.device)
    task, path = crops[0]
    paddle.read(Image.open(path), 'warm up', task)
    rows = []
    for task, path in crops:
        region = paddle.open(Image.open(path), task)
        draft = path.with_suffix('.txt').read_text(encoding='utf-8')
        row = {'task': task, 'name': path.stem, 'image': region.seconds,
               **measure(region, draft, args.trust, args.max_tokens)}
        rows.append(row)
        times = ' '.join(f"{row[m]['calls']}/{row[m]['seconds']:.1f}s" for m in MODES)
        print(f"{task} {path.stem} {times} same={row['exact']['same']}", flush=True)
        if args.out:
            result = {'device': paddle.device, 'trust': args.trust, 'rows': rows}
            args.out.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    report(paddle.device, rows)


if __name__ == '__main__':
    main()
