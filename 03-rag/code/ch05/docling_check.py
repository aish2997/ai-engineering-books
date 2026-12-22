"""Run the parse-quality check on Docling's output.

Run from the code/ folder:  python -m ch05.docling_check   (needs docling installed)
"""

from ch05.docling_parse import docling_markdown
from ch05.quality_check import passes, report

if __name__ == "__main__":
    text = docling_markdown()
    report("Docling", text)
    print("  passes the gate:", passes(text))
