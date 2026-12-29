# JUGAAD: **J**ust **U**se **G**rounded **A**uxiliaries for **A**ccelerated **D**ecoding

Faster PaddleOCR-VL, using text you already have from a cheaper OCR.

PaddleOCR-VL writes one token per call. If another OCR has already read the region, most of those tokens are known. Here each call also carries the next stretch of OCR text as a guess, and Paddle keeps the part it agrees with. At the first disagreement it writes its own token, finds its place in the OCR text again and carries on.

By default you get the text Paddle would have written without the draft, except for rare rounding differences when two tokens score almost the same. A bad draft costs time, not accuracy.

There is no training and there are no new weights. It runs stock `PaddlePaddle/PaddleOCR-VL-1.8` through Hugging Face Transformers.

## Run it

```bash
pip install -r requirements.txt
```
```bash
python read.py paragraph.png --draft paragraph.txt --compare
```

`paragraph.png` is one region cropped from a page, not a whole page. `paragraph.txt` is what your OCR read there. `--compare` reads it again without the draft. The first run downloads the model, about 2 GB.

```python
from PIL import Image
from paddle import Paddle
import tables

paddle = Paddle()  # CUDA, Apple GPU or CPU
text = paddle.read(Image.open('paragraph.png'), draft='what your OCR read')
table = paddle.read(Image.open('table.png'), draft=tables.draft([['Name', 'Age'], ['Ann', '41']]), task='table')
print(tables.rows(table))
```

Tasks are `ocr`, `table` and `formula` (LaTeX drafts).

If you can't tell which of several table structures is right, pass them all. After a rejection it continues with the one closest to what Paddle has written so far.

```python
merged = tables.draft([['Results', tables.LEFT], ['A', '41']])
separate = tables.draft([['Results', ''], ['A', '41']])
text = paddle.read(Image.open('table.png'), task='table', draft=merged, alternatives=[separate])
```

`--trust 0.1` also keeps draft tokens that Paddle gives at least a 10% probability. That takes fewer calls, but the text can differ from Paddle's own. It can't be combined with `alternatives`.

## Files

| File | |
|---|---|
| checker.py | The decoding loop. Works with any greedy decoder you wrap in a `step` function |
| paddle.py | PaddleOCR-VL as that decoder |
| tables.py | Rows of cells to Paddle's table format and back |
| read.py | Read one region |
| compare.py | Time a folder of regions with and without drafts |
| test_checker.py | Tests on a toy model |

## Measured

24 regions on an M2 Pro MacBook, with drafts from our own OCR, table and formula readers. The CPU column covers the first 12. Times are for decoding only. Encoding the image takes the same time either way and comes on top. I picked the guess sizes on 12 of the regions, and the other 12 did as well. Every text was identical with and without the draft.

| | Calls without draft | Calls with draft | Apple GPU | CPU |
|---|---|---|---|---|
| Text (8) | 1,847 | 238 | 3.3x faster | 1.6x |
| Tables (8) | 4,062 | 592 | 2.4x | 1.3x |
| Formulas (8) | 422 | 146 | 2.0x | 0.7x |

For the Apple GPU runs the images were encoded on the CPU first, because the whole model didn't fit in free memory. On the CPU the image alone takes 6 to 27 s, so drafts don't help much there.

I haven't tested CUDA, batches of regions or drafts from other OCRs.

## Not included

Page layout, the OCR that writes the drafts, and putting the regions back into a page.

## Licence

Apache 2.0, see `LICENSE`. PaddleOCR-VL is downloaded separately under its own licence.
