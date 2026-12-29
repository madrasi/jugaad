"""Read one cropped region with PaddleOCR-VL, using OCR text as the draft.

    python read.py region.png --draft draft.txt [--task table] [--trust 0.1] [--compare]
"""
import argparse
from pathlib import Path
import sys
import time

from PIL import Image

from paddle import TASKS, Paddle


def timed_read(region, *args):
    started = time.perf_counter()
    text, result = region.read(*args)
    seconds = time.perf_counter() - started
    return text, result, f'{seconds:.2f} s, {len(result.tokens)} tokens in {result.calls} calls'


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('image', type=Path)
    parser.add_argument('--draft', type=Path, help='text file with the OCR output for this region')
    parser.add_argument('--task', choices=TASKS, default='ocr')
    parser.add_argument('--trust', type=float,
                        help='also keep draft tokens at least this likely, 0 to 1 (can change text)')
    parser.add_argument('--compare', action='store_true', help='read it again without the draft')
    parser.add_argument('--device', help='cuda, mps or cpu (default: best available)')
    args = parser.parse_args()
    if args.trust is not None and not 0 < args.trust <= 1:
        parser.error('--trust must be above 0 and at most 1')
    draft = args.draft.read_text(encoding='utf-8') if args.draft else ''

    region = Paddle(device=args.device).open(Image.open(args.image), args.task)
    text, result, stats = timed_read(region, draft, args.trust)
    print(text)
    print(f'image: {region.seconds:.2f} s', file=sys.stderr)
    print(f'text: {stats}, {result.kept} tokens from the draft', file=sys.stderr)
    if args.compare:
        plain, _, stats = timed_read(region)
        print(f'without draft: {stats}, same text: {plain == text}', file=sys.stderr)


if __name__ == '__main__':
    main()
