# JUGAAD

I wanted to read documents on an iPhone. A small OCR model could already read most of a page. Why make a 0.9B model write it all out again, one token at a time?

JUGAAD lets the small reader go first. [PaddleOCR-VL 1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) checks a stretch of its work in parallel against the original image. The useful trick is what happens **after a mistake**.

```text
OCR draft      Total 18 due on Friday
Paddle keeps   Total
Paddle writes        13
Next guess              due on Friday
```

The words after `18` are still useful. Their scores aren't, because Paddle scored them assuming `18` was right. [The decoder](paddle.py) rolls back the cache. [The checker](checker.py) uses edit distance to find where to resume in the draft, even if OCR skipped or inserted a word.

On my iPhone 13 Pro, decoding went from **38.4 to 203.5 tokens/s** on [five pages](#what-got-faster). All 49 regions came out the same.

**This repo runs the verification loop on one cropped paragraph, table or formula at a time.** It uses stock weights through Transformers. The native iPhone app, page layout and full-page assembly are separate.

## Try it with a typo

Run these commands in a fresh Python 3.11 environment. The first read downloads about 2 GB of weights. This example makes the image and deliberately gets the amount wrong in the draft.

```bash
git clone https://github.com/madrasi/jugaad.git
cd jugaad
python -m pip install -r requirements.txt "pillow>=10.1"
python - <<'PY'
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

line = "Total 13 due on Friday. Please keep this receipt."
font = ImageFont.load_default(size=32)
image = Image.new("RGB", (int(font.getlength(line)) + 48, 90), "white")
ImageDraw.Draw(image).text((24, 22), line, font=font, fill="black")
image.save("receipt.png")
Path("receipt.txt").write_text(line.replace("13", "18"), encoding="utf-8")
PY
python read.py receipt.png --draft receipt.txt --compare
```

Look for the amount in the output, then compare the call counts and `same text`. Both reads share the image and prompt. The timer for text starts after that work. Fewer calls can still take longer, especially on CPU.

The default accepts a guess only when it's Paddle's first choice. Scores close to a tie can round differently in a block. `same text` compares the decoded strings after trimming whitespace. Both reads can still get the amount wrong.

## Let UniRec write the draft

Use the same image for a real OCR pass. [UniRec-0.1B](https://github.com/Topdu/OpenOCR/blob/main/docs/unirec.md) reads text and equations. Its [ONNX weights](https://huggingface.co/topdu/unirec_0_1b_onnx) download on first use.

```bash
python -m pip install openocr-python==0.2.0
python - <<'PY'
from pathlib import Path
from openocr import OpenOCR

reader = OpenOCR(task="unirec")
text, _ = reader(image_path="receipt.png", max_length=512)
print(text)
Path("unirec.txt").write_text(text, encoding="utf-8")
PY
python read.py receipt.png --draft unirec.txt --compare
```

For a typeset equation, give UniRec the equation crop and pass its LaTeX to `python read.py equation.png --task formula --draft equation.txt --compare`. The comparison excludes the time UniRec spent reading. Count that too if you're starting from pixels.

## When a table could have two layouts

Suppose the heading “Results” might span two columns. You can give the checker both versions. After a rejection it picks the draft that best matches the tokens written so far.

```python
from PIL import Image
from paddle import Paddle
import tables

merged = tables.draft([["Results", tables.LEFT], ["A", "41"]])
separate = tables.draft([["Results", ""], ["A", "41"]])

model = Paddle()
crop = model.open(Image.open("table.png"), task="table")
text, stats = crop.read(merged, alternatives=[separate])
print(tables.rows(text))
print(stats.calls, stats.kept, stats.finished)
```

[The table helper](tables.py) converts rows to [OTSL](https://arxiv.org/abs/2305.03393). `LEFT`, `UP` and `BOTH` continue a merged cell. An empty string creates an empty cell. Check `stats.finished` before using a long result. A false value means decoding hit the token limit.

## What got faster?

**iPhone 13 Pro.** On two XFUND forms and three PubTables pages, the Metal decoder wrote 4,927 tokens in 563 calls. All 45 text and four table transcripts matched serial decoding through the end token. Including setup, drafting and assembly, mean active time fell from **48.3 to 30.3 seconds per page**. Cooling pauses are outside that clock.

**M2 Pro MacBook.** An earlier version of this Python checker took 47.8 seconds of decoding down to 18.7 across 24 crops. I picked the block sizes on 12 crops. On the 12 I held back, decoding fell from 29.2 to 10.8 seconds with those settings. All 24 decoded strings matched. The CPU prepared the image features before the Apple GPU ran the decoder. The public script loads the whole model on one device, so it won't reproduce that split.

**NVIDIA L40S.** On 1,651 [OmniDocBench](https://github.com/opendatalab/OmniDocBench) pages, [vLLM](https://github.com/vllm-project/vllm) could already batch the regions. Waiting for the readers cost more than verification saved. With OpenOCRv2 AR, time inside Paddle fell from 913 to 847 ms per page, while image-to-Markdown time **rose from 1.025 to 1.718 seconds**. Both runs scored 97.13 to two decimals.

## How I made the page drafts

| Job | Model and implementation |
|---|---|
| Find regions and reading order | [PP-DocLayoutV4](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4) from [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) |
| Read lines | [OpenOCRv2](https://github.com/Topdu/OpenOCR) [detector and AR recognizer](https://huggingface.co/Yesianrohn/OpenOCRv2). The phone also used a small reader I trained on the recognizer's features, called Point. |
| Reconstruct tables | [AE3-TL](https://github.com/apexe3/ae3-table-extract) [weights](https://huggingface.co/APEXE3HQ/ae3-tl) supplied rows, columns and spans. I assigned OCR words to cells and serialized the grid as OTSL. |
| Draft equations | [UniRec](https://arxiv.org/abs/2512.21095) supplied LaTeX in later runs. The five-page phone comparison had no equation regions. |
| Verify each crop | [PaddleOCR-VL 1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) scored the drafts using the same image and task prompt as the serial reader. |

For your own measurements, put matching `name.png` and `name.txt` pairs under `crops/ocr/`, `crops/table/` or `crops/formula/`. Run `python compare.py crops --out results.json`. Compare `alone` and `exact`, and check that both finished. The third pass, `trust`, accepts guesses with at least 10% probability by default. It can change the answer.

Related work includes [speculative decoding](https://arxiv.org/abs/2211.17192) and [hierarchical speculative decoding for document parsing](https://arxiv.org/abs/2602.12957), which also checks drafts at the page level.

[Apache 2.0](LICENSE). Each model has its own licence.
