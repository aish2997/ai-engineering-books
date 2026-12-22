"""The cost of one request, computed from its usage.

Run from the code/ folder:  python -m ch08.usage_cost
"""

from ch08.pricing import OPUS, PRICES_CHECKED, Usage, cost, from_openai


def main() -> None:
    print(f"Prices for {OPUS.model}, per million tokens, checked {PRICES_CHECKED}:")
    print(f"  input ${OPUS.input:.2f}   output ${OPUS.output:.2f}   cache write (5 min) ${OPUS.cache_write_5m:.2f}"
          f"   cache write (1 h) ${OPUS.cache_write_1h:.2f}   cache read ${OPUS.cache_read:.2f}\n")

    cases = [
        ("no caching", Usage(input=30_640, output=350)),
        ("first request, writes the cache", Usage(input=40, cache_write_5m=30_600, output=350)),
        ("later request, reads the cache", Usage(input=40, cache_read=30_600, output=350)),
    ]
    print(f"{'request':<34}{'prompt':>8}{'input $':>10}{'output $':>10}{'total $':>10}")
    for name, usage in cases:
        total = cost(usage, OPUS)
        output = usage.output * OPUS.output / 1_000_000
        print(f"{name:<34}{usage.prompt_tokens:>8,}{total - output:>10.4f}{output:>10.4f}{total:>10.4f}")

    print("\nThe same cache hit as OpenAI would report it (input_tokens includes the cached part):")
    usage = from_openai(input_tokens=30_640, cached_tokens=30_600, cache_write_tokens=0, output_tokens=350)
    print(f"  uncached input {usage.input}, cache read {usage.cache_read:,}, output {usage.output}")


if __name__ == "__main__":
    main()
