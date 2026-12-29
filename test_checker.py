"""Run with pytest, or python test_checker.py. Uses a toy model, no weights needed."""
import random

import tables
from checker import Place, check

END = 0


def toy_model(answer):
    """Writes `answer`, then END. Off that path it writes arbitrary tokens."""
    def step(text, guess):
        seq = text + guess
        choices = []
        for i in range(len(text), len(seq) + 1):
            if i <= len(answer) and seq[:i] == answer[:i]:
                choices.append((answer + [END])[i])
            else:
                choices.append(1 + hash(tuple(seq[:i])) % 50)
        return choices, [0. if g == c else -5. for g, c in zip(guess, choices)]
    return step


def recording(step, guesses):
    def wrapped(text, guess):
        guesses.append((list(text), list(guess)))
        return step(text, guess)
    return wrapped


def corrupt(rng, tokens, rate):
    """Drops, replaces or inserts a token at `rate`."""
    out = []
    for token in tokens:
        r = rng.random()
        if r < rate / 3:
            continue
        if r < 2 * rate / 3:
            out.append(rng.randint(1, 50))
        elif r < rate:
            out += [token, rng.randint(1, 50)]
        else:
            out.append(token)
    return out


def test_output_never_depends_on_the_draft():
    rng = random.Random(0)
    for rate in (0, .02, .1, .5, 1):
        for _ in range(200):
            answer = [rng.randint(1, 50) for _ in range(rng.randint(0, 300))]
            got = check(toy_model(answer), corrupt(rng, answer, rate), END)
            assert got.finished and got.tokens == answer
            assert got.calls <= len(answer) + 1


def test_resumes_after_a_wrong_token():
    guesses = []
    got = check(recording(toy_model([1, 5, 2, 3, 4]), guesses), [1, 6, 2, 3, 4], END)
    assert got.tokens == [1, 5, 2, 3, 4]
    assert guesses == [([], [1, 6, 2, 3, 4]), ([1, 5], [2, 3, 4])]


def test_no_draft():
    assert check(toy_model([5, 6, 7]), [], END).calls == 4


def test_max_tokens():
    got = check(toy_model([5] * 50), [5] * 50, END, max_tokens=20)
    assert got.tokens == [5] * 20 and not got.finished


def test_end_token_in_draft():
    got = check(toy_model([5, 6]), [5, 6, END, 7, 8], END)
    assert got.finished and got.tokens == [5, 6]


def test_trust_keeps_likely_tokens():
    assert check(toy_model([5, 6, 7]), [5, 9, 7], END, trust=.001).tokens[:2] == [5, 9]


def test_alternatives():
    answer = [4, 2, 3, 5, 6, 9]
    for other in (answer, [4, 2, 3, 1], [], answer + [10]):
        guesses = []
        got = check(recording(toy_model(answer), guesses), [4, 8, 7], END, alternatives=[other])
        assert got.finished and got.tokens == answer
        if other == answer:
            assert [guess for _, guess in guesses] == [[4, 8, 7], answer[2:]]


def test_place_skips_an_extra_draft_token():
    place = Place([9, 1, 2, 3, 4])
    for token in (1, 2, 3):
        place.write(token)
    assert place.at == 4


def test_tables_round_trip():
    table = [['Results', tables.LEFT], ['A', ''], [tables.UP, '41']]
    text = tables.draft(table)
    assert text == '<fcel>Results<lcel><nl><fcel>A<ecel><nl><ucel><fcel>41<nl>'
    assert tables.rows(text) == table


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print('ok', name)
