"""Exercise 1: the cost of a five-call run, by hand, with and without prompt caching.

Run from the code/ folder:  python -m ch14.solutions.ex1_cost_by_hand
"""

from ch14.meter import LARGE, PRICES

PREFIX = 3000  # system prompt + tools, identical on every call
GROWTH = 400  # tokens each turn adds to the history (the reply and the tool result)
OUTPUT = 150  # output tokens per call
CALLS = 5


def main() -> None:
    p = PRICES[LARGE]
    plain = cached = 0.0
    previous = 0
    print(f"{'call':>4}{'input':>7}{'read':>7}{'written':>9}{'plain $':>10}{'cached $':>10}")
    for n in range(CALLS):
        tokens_in = PREFIX + GROWTH * n
        read = previous  # everything the previous call sent is this call's prefix
        written = tokens_in - read
        plain_call = (tokens_in * p.input + OUTPUT * p.output) / 1e6
        cached_call = (read * p.cache_read + written * p.cache_write + OUTPUT * p.output) / 1e6
        plain, cached = plain + plain_call, cached + cached_call
        print(f"{n + 1:>4}{tokens_in:>7}{read:>7}{written:>9}{plain_call:>10.5f}{cached_call:>10.5f}")
        previous = tokens_in
    print(f"total: plain ${plain:.5f}, cached ${cached:.5f}, saving {1 - cached / plain:.0%}")
    print("The first call is dearer with caching (a 1.25x write); every later call is cheaper.")
    print("A run with a single model call and a cold cache therefore costs more with caching on.")


if __name__ == "__main__":
    main()
