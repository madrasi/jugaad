"""PaddleOCR-VL from Hugging Face, wired up to checker.py."""
import time

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, DynamicCache

from checker import check

MODEL = 'PaddlePaddle/PaddleOCR-VL-1.8'
TASKS = {'ocr': 'OCR:', 'table': 'Table Recognition:', 'formula': 'Formula Recognition:'}


def best_device():
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


class Paddle:
    def __init__(self, model=MODEL, device=None):
        self.device = device or best_device()
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, device_map=self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model)
        self.tokenizer = self.processor.tokenizer
        self.end = self.tokenizer.convert_tokens_to_ids('</s>')

    def open(self, image, task='ocr'):
        return Region(self, image.convert('RGB'), task)

    def read(self, image, draft='', task='ocr', trust=None, *, alternatives=()):
        """Text of one cropped region. For tables, build the draft with tables.draft()."""
        text, _ = self.open(image, task).read(draft, trust, alternatives=alternatives)
        return text


class Region:
    """One crop, encoded once. It can be read several times with different drafts."""

    @torch.inference_mode()
    def __init__(self, paddle, image, task):
        self.paddle = paddle
        self.cache = DynamicCache()
        started = time.perf_counter()
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': image},
            {'type': 'text', 'text': TASKS[task]},
        ]}]
        prompt = paddle.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors='pt').to(paddle.device)
        self.prompt_length = prompt['input_ids'].shape[1]
        self.first_logits = self.forward(logits_to_keep=1, **prompt)
        self.first_logits.argmax().item()  # wait for the GPU before stopping the clock
        self.seconds = time.perf_counter() - started

    def forward(self, **inputs):
        return self.paddle.model(**inputs, cache=self.cache, use_cache=True).logits[0]

    def step(self, text, guess, scored):
        # The cache ends before the last token of `text`. Drop anything after that, it was rejected.
        extra = self.cache.get_seq_length() - self.prompt_length - max(0, len(text) - 1)
        if extra:
            self.cache.crop(-extra)
        logits = [] if text else [self.first_logits]
        new = text[-1:] + guess
        if new:
            ids = torch.tensor([new], device=self.paddle.device)
            logits.append(self.forward(input_ids=ids, logits_to_keep=len(new)))
        logits = torch.cat(logits)
        choices = logits.argmax(-1).tolist()
        if not scored or not guess:
            return choices, None
        ids = torch.tensor(guess, device=self.paddle.device)[:, None]
        scores = logits[:-1].float().log_softmax(-1).gather(1, ids)[:, 0]
        return choices, scores.tolist()

    @torch.inference_mode()
    def read(self, draft='', trust=None, max_tokens=4096, *, alternatives=()):
        """Returns the text and the checker's Reading. No draft means plain greedy decoding."""
        def encode(s):
            return self.paddle.tokenizer.encode(s, add_special_tokens=False)

        def step(text, guess):
            return self.step(text, guess, scored=trust is not None)

        # Long guesses are slow on a Mac or CPU. The CUDA sizes are a guess, I haven't timed them.
        cuda = str(self.paddle.device).startswith('cuda')
        guess_size, retry_size = (256, 48) if cuda else (32, 4)
        result = check(step, encode(draft), self.paddle.end, max_tokens, trust, guess_size,
                       retry_size, alternatives=[encode(s) for s in alternatives])
        text = self.paddle.tokenizer.decode(result.tokens, skip_special_tokens=False)
        return text.strip(), result
