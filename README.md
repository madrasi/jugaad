# JUGAAD

**J**ust **U**se **G**rounded **A**uxiliaries for **A**ccelerated **D**ecoding

**Speculative decoding for document OCR using external drafts**

[Blog](https://fwdpush.com/posts/jugaad/)

JUGAAD uses text, table structure or LaTeX from a smaller recognizer to accelerate greedy decoding with [PaddleOCR-VL 1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8). The verifier scores a block of draft tokens in parallel against the original image. On the first mismatch, it commits the matching prefix and its own prediction, discards the rejected cache entries, and realigns the draft using bounded edit distance.

This repository provides the [verification algorithm](checker.py), a [Transformers implementation](paddle.py) and [OTSL table utilities](tables.py). Inference operates on **one cropped region**. It requires no training or changes to the verifier weights.

## Results

| Implementation | Evaluation set | Metric | Baseline | With drafts |
|---|---|---|---:|---:|
| iPhone 13 Pro · Metal | 2 XFUND forms and 3 PubTables pages | Decode throughput ↑ | 38.4 tokens/s | **203.5 tokens/s** |
| iPhone 13 Pro · Metal | Same 5 pages | Mean active time ↓ | 48.3 s/page | **30.3 s/page** |
| M2 Pro · Transformers | 12 held-out crops | Total decode time ↓ | 29.2 s | **10.8 s** |
| L40S · vLLM | 1,651 [OmniDocBench](https://github.com/opendatalab/OmniDocBench) pages | Mean image-to-Markdown time ↓ | **1.025 s/page** | 1.718 s/page |

Each baseline used the same verifier without drafts. The native iOS and vLLM implementations are separate from this release.

- **iPhone.** All 49 transcripts matched serial decoding through the end token. Active time includes setup, drafting and assembly, excluding cooling pauses.
- **Mac.** The block sizes were selected on 12 additional crops. All 24 decoded strings matched. The benchmark used an earlier checker with CPU image encoding and GPU decoding. The released script runs both stages on one device.
- **Server.** OpenOCRv2 AR drafting reduced mean time inside Paddle from 913 to 847 ms/page. Draft generation increased total latency. Both pipelines scored 97.13 overall to two decimal places.

## Installation

Python 3.11. The first inference downloads approximately 2 GB of model weights.

```bash
git clone https://github.com/madrasi/jugaad.git
cd jugaad
python -m pip install -r requirements.txt "pillow>=10.1"
```

## Inference

```bash
python read.py paragraph.png --draft paragraph.txt --compare
python read.py table.png --task table --draft table.otsl --compare
python read.py equation.png --task formula --draft equation.tex --compare
```

Drafts are UTF-8 files containing plain text, [OTSL](https://arxiv.org/abs/2305.03393) or LaTeX. `--compare` runs greedy decoding on the same encoded crop and reports decode time, call counts and equality of the trimmed output strings.

By default, the checker accepts only tokens matching the verifier's argmax. Floating-point rounding near ties can change the output. The optional `--trust 0.1` also accepts draft tokens with probability ≥ 0.1 and can change the transcription.

<details>
<summary>Self-contained example with a single substitution</summary>

The image contains `13`. The draft contains `18`.

```bash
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

</details>

<details>
<summary>OCR draft generation with UniRec-0.1B</summary>

The following commands use the crop from the preceding example. [UniRec ONNX weights](https://huggingface.co/topdu/unirec_0_1b_onnx) download on first use.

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

</details>

<details>
<summary>Alternative table structures</summary>

The two drafts differ in whether the first cell spans both columns. After a rejection, the checker selects the draft closest to the committed prefix. Alternatives require greedy verification.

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

`stats.finished` indicates whether decoding reached the end token before the length limit.

</details>

## Evaluation

Place matching `name.png` and `name.txt` files under `crops/ocr/`, `crops/table/` or `crops/formula/`.

```bash
python compare.py crops --out results.json
```

[compare.py](compare.py) measures serial (`alone`), greedy draft verification (`exact`) and threshold-based verification (`trust`). Decode times exclude draft generation, image encoding and prompt prefill. Check `finished` for truncation. Output agreement measures fidelity to the verifier. OCR accuracy requires ground truth.

## Models and references

| Component | Model | Role in the full-page experiments |
|---|---|---|
| Layout | [PP-DocLayoutV4](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4) · [Code](https://github.com/PaddlePaddle/PaddleOCR) | Region detection and reading order |
| Text | [OpenOCRv2](https://huggingface.co/Yesianrohn/OpenOCRv2) · [Code](https://github.com/Topdu/OpenOCR) | Line detection and transcription. The phone also used Point, an auxiliary reader trained on OpenOCR features. |
| Tables | [AE3-TL](https://huggingface.co/APEXE3HQ/ae3-tl) · [Code](https://github.com/apexe3/ae3-table-extract) | Row, column and span detection. OCR words were assigned to cells and serialized as OTSL. |
| Formulas | [UniRec-0.1B](https://huggingface.co/topdu/unirec-0.1b) · [Code](https://github.com/Topdu/OpenOCR/blob/main/docs/unirec.md) | LaTeX drafts in later experiments. The five-page phone evaluation contained no formula regions. |
| Verification | [PaddleOCR-VL 1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) · [Report](https://arxiv.org/abs/2612.04209) | Greedy verification against each image crop |

Related methods include [speculative decoding](https://arxiv.org/abs/2211.17192) and [hierarchical speculative decoding for document parsing](https://arxiv.org/abs/2602.12957).

## License

[Apache 2.0](LICENSE). Model weights are subject to their respective licenses.
