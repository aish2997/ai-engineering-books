"""Exercise 4: the same fee table from HTML, with the standard library.

Run from the code/ folder:  python -m ch05.solutions.ex4_html_table

HTML already says what is a heading, a paragraph and a table cell, so the
parser's job is to keep that and drop the page furniture (navigation,
scripts, the cookie banner).
"""

from html.parser import HTMLParser

PAGE = """
<html><head><title>Schedule 1</title><script>track()</script></head><body>
<nav>Home | Contracts | Log out</nav>
<h2>Schedule 1: Fees</h2>
<p>Monthly fees in EUR, by Contract Year.</p>
<table>
<tr><th>Service</th><th>Year 1</th><th>Year 2</th><th>Year 3</th></tr>
<tr><td>Platform licence</td><td>6,500</td><td>6,900</td><td>7,300</td></tr>
<tr><td>Premium support</td><td></td><td>9,800</td><td>10,300</td></tr>
</table>
<footer>Brightwater Systems Ltd</footer>
</body></html>
"""

SKIP = {"script", "style", "nav", "footer", "head"}


class ToMarkdown(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self.row: list[str] | None = None
        self.rows = 0
        self.skipping = 0
        self.text = ""

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.skipping += 1
        elif tag == "tr":
            self.row = []
        self.text = ""

    def handle_data(self, data):
        if not self.skipping:
            self.text += data

    def handle_endtag(self, tag):
        text = " ".join(self.text.split())
        if tag in SKIP:
            self.skipping -= 1
        elif tag in ("td", "th") and self.row is not None:
            self.row.append(text)  # an empty cell is appended as "", not skipped
        elif tag == "tr" and self.row is not None:
            self.out.append("| " + " | ".join(self.row) + " |")
            self.rows += 1
            if self.rows == 1:
                self.out.append("|" + " --- |" * len(self.row))
            self.row = None
        elif tag == "h2":
            self.out.append(f"## {text}\n")
        elif tag == "p":
            self.out.append(f"{text}\n")
        self.text = ""


if __name__ == "__main__":
    parser = ToMarkdown()
    parser.feed(PAGE)
    print("\n".join(parser.out))
