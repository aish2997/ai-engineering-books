"""The same pairs as toy_limits, scored by a real embedding model.

Run from the code/ folder:  python -m ch03.limits_real
"""

from ch03.real_model import MINILM, STEmbedder
from ch03.toy_limits import report

if __name__ == "__main__":
    report(f"{MINILM}", STEmbedder(MINILM).embed)
