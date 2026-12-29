"""Speculative decoding, with OCR output as the draft instead of a small language model.

The model is behind `step`, see paddle.py for an example.
"""
from dataclasses import dataclass, field
from math import log


@dataclass
class Reading:
    tokens: list = field(default_factory=list)
    calls: int = 0
    kept: int = 0           # tokens that came from the draft
    finished: bool = False  # False if we ran into max_tokens


class Place:
    """Current position in the draft, so we can pick it up again after a correction.

    This is one row of the edit distance table between the output and every prefix of the
    draft. Only the cells within `reach` of the current position are updated.
    """

    def __init__(self, draft, reach=128):
        self.draft = draft
        self.reach = reach
        self.at = 0
        self.cost = list(range(len(draft) + 1))
        self.run = [0] * (len(draft) + 1)  # length of the matching suffix, breaks ties

    def write(self, token):
        cost, run = self.cost, self.run
        low = max(0, self.at - self.reach)
        high = min(len(self.draft), self.at + self.reach)
        diag_cost, diag_run = cost[low], run[low]
        cost[low] += 1
        run[low] = 0
        best = low
        for j in range(low + 1, high + 1):
            match = self.draft[j - 1] == token
            new_cost = min(diag_cost + (not match), cost[j] + 1, cost[j - 1] + 1)
            new_run = diag_run + 1 if match else 0
            diag_cost, diag_run = cost[j], run[j]
            cost[j], run[j] = new_cost, new_run
            # <= takes the later position on a tie: a replaced token rather than a missing one
            if (new_cost, -new_run) <= (cost[best], -run[best]):
                best = j
        self.at = best


def check(step, draft, end, max_tokens=4096, trust=None, guess_size=256, retry_size=48, *,
          alternatives=()):
    """Greedy decoding that verifies `draft` in blocks. All tokens are ids.

    step(text, guess) returns (choices, scores). `choices` is the argmax at each position of
    the guess plus the one after it. `scores` holds the log probability of each guessed token
    and is only read when `trust` is set.

    With trust=None the output is what the model would write without a draft. With trust=0.1
    a draft token is also kept if the model gives it a probability of at least 0.1. That takes
    fewer calls but can change the output.

    Guesses start at `guess_size` tokens, drop to `retry_size` after a rejection and double
    each time one is fully accepted. After a rejection we continue with whichever of `draft`
    and `alternatives` is closest to the output so far.
    """
    if alternatives and trust is not None:
        raise ValueError('alternatives only work with trust=None')
    min_score = None if trust is None else log(trust)
    # An end token inside a draft could be accepted halfway through a guess
    places = [Place([t for t in d if t != end]) for d in (draft, *alternatives)]
    place = places[0]
    size = guess_size
    out = Reading()
    text = out.tokens

    while len(text) < max_tokens:
        room = max_tokens - len(text) - 1
        guess = place.draft[place.at:place.at + min(size, room)]
        choices, scores = step(text, guess)
        out.calls += 1

        n = 0
        while n < len(guess) and (
                guess[n] == choices[n] or (trust is not None and scores[n] >= min_score)):
            n += 1
        out.kept += n
        text += guess[:n]
        if choices[n] == end:
            out.finished = True
            break
        text.append(choices[n])

        for p in places:
            for token in text[-n - 1:]:
                p.write(token)
        if n == len(guess):
            size = min(2 * size, guess_size)
        else:
            size = retry_size
            place = max(places, key=lambda p: (-p.cost[p.at], p.run[p.at], p is place))
    return out
