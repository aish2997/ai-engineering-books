# Chapter 5: Document parsing

**What you will learn**

- Why parsing sets the ceiling for everything after it: text the parser loses or scrambles cannot be retrieved, and a model cannot answer from it.
- What a PDF file actually stores, and the six ways that turns into bad text: reading order, repeated headers and footers, hyphenation, flattened tables, footnotes and scanned pages.
- How layout-aware parsing rebuilds headings, paragraphs, tables and page numbers from word positions, and when to use a vision-capable model instead.
- How to keep a table as a table, and which metadata to capture at parse time so that citations work later.
- How to check parse quality on a sample before indexing, and how to build a parsing step you can re-run when the parser improves.

Chapters 2 to 4 searched over clean Markdown files. Real corpora arrive as PDFs, Word files, web pages, slides and email. **Parsing** is the step that turns each of those files into text plus structure: what the headings are, where each paragraph starts and ends, which numbers sit in which table cell, which page everything came from. It is the first step of ingestion (the offline half of the pipeline from chapter 1: parse, chunk, index), and it gets the least attention, because a parser always returns something and that something looks like text.

The rule of this chapter: **what the parser loses, nothing downstream can find.** Search and the language model both work on the parser's output. If the parser put the fee for year 3 in the year 2 position, every later stage will handle that wrong number faithfully.

The code is in `code/ch05/`. Run scripts from the `code/` folder. This chapter needs three extra packages (`reportlab`, `pypdf`, `pdfplumber`), listed in `ch05/requirements.txt`. The outputs below were produced with pypdf 7.3.1, pdfplumber 0.11.11 and reportlab 5.1.3.

## Case: Lexa ingests a contract

Lexa is a legal assistant: lawyers ask questions about contracts and get answers with citations to the clause. A law firm uploads its first batch of client contracts as PDFs. One of them is a master services agreement between a software supplier and a logistics company: two pages, set in two columns, nine numbered sections, a fee schedule as a table, a header and footer on each page, and one footnote.

The contract is fictional. Its content illustrates a document layout and is not legal drafting or legal advice. The source is `ch05/contract.py`, and `ch05/make_pdf.py` turns it into a real PDF, `ch05/data/halden-msa.pdf`, which is also in the repository:

```text
$ python -m ch05.make_pdf
wrote ch05/data/halden-msa.pdf (4,909 bytes)
```

Open it in a PDF viewer before reading on. To a person it is an ordinary, well-formatted contract. The fee schedule at the end looks like this:

| Service | Year 1 | Year 2 | Year 3 |
| --- | --- | --- | --- |
| Platform licence | 6,500 ¹ | 6,900 | 7,300 |
| Standard support | 4,200 | 4,450 | 4,700 |
| Premium support | | 9,800 | 10,300 |
| Implementation service | 2,400 | | |
| Additional depot (each) | 350 | 350 | 375 |

Monthly fees in EUR. A blank cell means the service is not provided in that year: premium support starts in year 2, and the implementation service ends after year 1.

A lawyer asks Lexa: "What is the monthly fee for Premium support in contract year 2?" The answer is EUR 9,800. Lexa's first version answers EUR 10,300, with a citation. The rest of the chapter explains why, fixes it, and builds the check that would have caught it before a lawyer did.

## What a PDF actually contains

A PDF is a set of instructions for drawing a page. For text, the instructions say: select this font at this size, move to these coordinates, paint these characters. A PDF viewer follows them and you see a page.

The file does not say what a paragraph is. It has no notion of a column, a heading, a table or a row. A "table" is some text painted at coordinates that happen to line up, plus some lines drawn between them. A "heading" is text in a bolder font. The instructions also do not have to come in reading order: a program may paint the page top to bottom, column by column, or all the bold text first. The page looks the same in each case.

The text you can get out of a PDF is called its **text layer**: the characters named in those drawing instructions. A parser reads the text layer and has to guess everything else. The order in which a person would read the text is the **reading order**, and recovering it from positions is the parser's first job.

The sample PDF is painted the way a line-by-line renderer writes it: each page from top to bottom, one visual line at a time, left to right. That is one common order, chosen here because it shows the problem. With a different producer the same page could extract in perfect order. You cannot tell from looking at the page, which is why you check.

## Naive extraction

The simplest thing to do is ask a PDF library for the text. `pypdf` is a widely used pure-Python PDF library, and `ch05/naive_extract.py` uses it in three lines:

```python
def naive_text(path: Path = PDF) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() for page in reader.pages)
```

Here is part of what it returns:

```text
$ python -m ch05.naive_extract
2 pages, 49 lines, 525 words

--- page 1, lines 5 to 16 ---
1. Definitions 5. Service levels
1.1 Services means the hosted route-planning platform 5.1 The Supplier shall keep the platform available 99.5
and the support services described in Schedule 1. percent of each calendar month, excluding planned
1.2 Contract Year means each period of twelve months maintenance.
starting on the Effective Date or on an anniversary of it. 5.2 If availability falls below that level the Customer is
entitled to a service credit of 5 percent of the monthly
2. Services platform fee.
2.1 The Supplier shall provide the Services to the
Customer with reasonable skill and care. 6. Confidentiality
2.2 The Supplier may change the Services where the 6.1 Each party shall keep the other party's confidential
change does not materially reduce their functionality. information secret and use it only to perform this Agree-
2.3 The Customer shall give the Supplier the information ment.

--- the schedule ---
Schedule 1: Fees
Monthly fees in EUR, by Contract Year. A blank cell means the service is not provided in that year.
Service Year 1 Year 2 Year 3
1Platform licence 6,500 6,900 7,300
Standard support 4,200 4,450 4,700
Premium support 9,800 10,300
Implementation service 2,400
Additional depot (each) 350 350 375
1 Fees exclude value added tax. From Year 2 the fees in this Schedule are the maximum the Supplier may charge.
```

Every word of the contract is there. That is what makes this failure easy to miss: a quick look, or a search for one keyword, says the extraction worked. Read it as a sentence and it has not. Each kind of damage in this output is a standard one.

**Reading order.** pypdf's default mode returns text in the order it was painted, so each output line is a line of the left column followed by a line of the right. Clause 1.1 now reads "Services means the hosted route-planning platform 5.1 The Supplier shall keep the platform available 99.5 and the support services described in Schedule 1. percent of each calendar month". Two clauses are woven into each other. A chunk cut from this text holds halves of unrelated obligations, its embedding is the average of both, and a model asked to quote the availability commitment will quote a sentence that exists in no contract.

**Headers and footers.** The line "Master Services Agreement MSA-2026-0417 | Brightwater Systems Ltd and Halden Logistics AB" appears at the top of both pages and "Confidential. Brightwater Systems Ltd. Page 1 of 2" at the bottom. In a 60-page contract that is 120 lines of noise, and they land in the middle of whatever sentence was running across the page break. Clause 8.2 starts on page 1 and ends on page 2; in the naive text a footer and a header sit inside it. Repeated lines also pollute search: every chunk that swallowed a header now matches a query for the supplier's name.

**Hyphenation.** The typesetter broke "Agreement" at the end of a line as "Agree-" and "ment." In the extracted text those are two tokens, and neither is the word. Keyword search for "agreement" does not match them, and here the column interleaving has put "2.3 The Customer shall give the Supplier the information" between the two halves.

**Tables.** The fee table has become five lines of words and numbers with single spaces between them. The row for premium support reads `Premium support 9,800 10,300`. The original row had an empty first cell; the flattened text has no trace of it. Nothing in that line says whether the two numbers belong to years 1 and 2 or years 2 and 3. This is the important kind of loss: it is not noise that a smarter reader could see through. The information is gone.

**Footnotes.** The footnote marker, a small raised "1" after the 6,500, was painted slightly higher than its row, so it comes out first: `1Platform licence`. In other documents the marker lands after the number and you get `6,5001`, a fee ten times too large with nothing to flag it. The footnote text itself appears as a line starting with a stray "1", and elsewhere on page 1, where clause 4.1 wraps after "Schedule", the output has a line that begins `1. property rights.`, which looks exactly like a section heading.

**Scanned pages.** The sixth problem is not in this file. A contract that was printed, signed and scanned is a PDF containing one picture per page and no text layer at all. `extract_text()` returns an empty string, with no error. If your pipeline does not count characters per page, such documents are indexed as empty and are silently unfindable.

pypdf also has a layout mode, `extract_text(extraction_mode="layout")`, which keeps the two columns side by side with a wide gap between them. It looks better and reads the same, line by line across the gutter (exercise 1).

## OCR and its errors

**OCR** (optical character recognition) is how you get text from a picture of a page: a model looks at the pixels and outputs characters with their positions. A scanned PDF has to go through OCR before anything else can happen. Many PDFs are mixed, with a text layer on most pages and scanned pages for the signed annexes, so decide per page: if a page yields almost no characters but is not blank, send it to OCR.

OCR output has its own errors, different from the ones above:

- **Character confusions.** `l`, `I` and `1`; `O` and `0`; `rn` and `m`; `5` and `S`. In prose a reader corrects these without noticing. In a contract, "EUR 4,2OO" or a clause reference "7.l" breaks exact-match search and any code that parses amounts.
- **Dropped and merged characters.** A decimal point lost in "99.5" gives "995". A faint minus sign disappears.
- **No reliable confidence.** OCR engines report a confidence per word, and low confidence is worth routing to review, but a confidently wrong digit is common.

Modern OCR is good on clean scans. In practice, validate numbers and identifiers (does this amount parse, does this clause number exist), and record for every page whether its text came from the text layer or from OCR.

## Layout-aware parsing

**Layout-aware parsing** uses where the text sits on the page, and how it looks, to rebuild the **document structure**: the title, the hierarchy of headings, paragraphs, lists, tables with rows and columns, footnotes, and the page each came from. There are two ways to do it. You can write rules over word positions for a document family you know, or you can use a tool with a trained layout model that recognises page regions in general. This section does the first, by hand, so you can see what the second automates. The tool walkthrough does the second.

`pdfplumber` is a library that exposes every word of a PDF with its coordinates, font name and font size, and can find tables from their ruling lines. `ch05/layout_parse.py` builds a parser on it in five steps.

**1. Tables first, from the ruling lines.** The table in this contract is drawn with lines. `page.find_tables()` returns each table's bounding box and the box of every cell. The parser collects the words inside each cell box, so a cell with no words stays an empty string:

```python
def _table_rows(table: Any, words: list[dict]) -> tuple[list[list[str]], list[str]]:
    """Read a ruled table cell by cell. Returns the rows and the footnote markers seen."""
    rows, markers = [], []
    for row in table.rows:
        cells = []
        for box in row.cells:
            ...
            inside = [w for w in words if x0 <= (w["x0"] + w["x1"]) / 2 <= x1 and top <= (w["top"] + w["bottom"]) / 2 <= bottom]
            text = " ".join(w["text"] for w in inside if w["size"] >= SMALL)
            for w in inside:
                if w["size"] < SMALL:
                    markers.append(w["text"])
                    text += f" [^{w['text']}]"
            cells.append(text)
        rows.append(cells)
    return rows, markers
```

Font size does a second job here: a word smaller than 6.5 points inside a cell is a superscript, so the raised "1" becomes a footnote marker `[^1]` attached to its cell instead of a digit glued to a number. The table's words are then removed from the page so they are not read twice.

**2. Drop what repeats on every page.** A header or footer is a line with the same text at the same height on every page, apart from the page number. Mask the digits, compare, and drop the lines that every page shares:

```python
def _pattern(line: Line) -> tuple[str, int]:
    """A line's text with digits masked, and its height on the page: equal for a repeated header."""
    return re.sub(r"\d+", "#", line.text), round(line.top)
```

The header is not thrown away entirely: the contract number `MSA-2026-0417` is read from it and becomes the document id.

**3. Read the columns in order.** Words are grouped into visual lines, and a line is cut wherever there is a horizontal gap wider than 14 points, which is the gutter. A line segment that starts right of the page's centre belongs to the right column. Within the vertical band where a right column exists, the parser emits the whole left column, then the whole right column. Lines above and below that band (the title, the preamble, the schedule) span the page and stay where they are.

**4. Rebuild headings and paragraphs.** A bold line is a heading. A line that starts with a clause number such as `4.2` starts a new paragraph. Any other line continues the open paragraph, and if the paragraph so far ends in a hyphen and the new line starts with a lower-case letter, the hyphen is removed and the halves are joined. Because bold is the test for a heading, the stray `1. property rights` line is correctly treated as the end of clause 4.1. Paragraphs are assembled over the whole ordered stream, so clause 8.2 is joined across the page break.

**5. Footnotes.** Text smaller than the body size at the foot of a page, starting with a marker, becomes a footnote element.

The result is a list of elements, each with its kind, text, page and section:

```python
@dataclass
class Element:
    kind: str  # "title", "heading", "paragraph", "table" or "footnote"
    text: str
    page: int
    section_path: list[str] = field(default_factory=list)
    label: str = ""  # clause number or footnote marker
    rows: list[list[str]] = field(default_factory=list)  # for tables: header row first
```

Rendered as Markdown (shortened here to the parts that were damaged before):

```text
$ python -m ch05.layout_parse
MSA-2026-0417 | Master Services Agreement | {'source_file': 'halden-msa.pdf', 'source_sha256': '475d8069546004ec', 'pages': 2, 'effective_date': '1 March 2026', 'parser': 'layout', 'parser_version': '2'}

# Master Services Agreement

This Master Services Agreement (the Agreement) is made on 1 March 2026 between Brightwater Systems Ltd (the Supplier) and Halden Logistics AB (the Customer).

## 1. Definitions

1.1 Services means the hosted route-planning platform and the support services described in Schedule 1.

1.2 Contract Year means each period of twelve months starting on the Effective Date or on an anniversary of it.
...
## 6. Confidentiality

6.1 Each party shall keep the other party's confidential information secret and use it only to perform this Agreement.
...
8.2 Either party may terminate immediately if the other commits a material breach and does not remedy it within thirty (30) days of notice.

## 9. Governing law

9.1 This Agreement is governed by the laws of Sweden. The courts of Stockholm have exclusive jurisdiction.

## Schedule 1: Fees

Monthly fees in EUR, by Contract Year. A blank cell means the service is not provided in that year.

| Service | Year 1 | Year 2 | Year 3 |
| --- | --- | --- | --- |
| Platform licence | 6,500 [^1] | 6,900 | 7,300 |
| Standard support | 4,200 | 4,450 | 4,700 |
| Premium support |  | 9,800 | 10,300 |
| Implementation service | 2,400 |  |  |
| Additional depot (each) | 350 | 350 | 375 |

[^1]: Fees exclude value added tax. From Year 2 the fees in this Schedule are the maximum the Supplier may charge.
```

Be clear about what this parser is: about 200 lines of rules tuned to one family of documents, with two columns split at the page centre, ruled tables, bold headings and numbered clauses. A borderless table or a third column would need new rules, and de-hyphenation by rule would wrongly join a genuine compound such as "third-party" if a line broke at its hyphen. Hand-written rules are a reasonable choice when documents come from a few templates. For a mixed corpus you want a tool with a trained layout model, and you still want the checks below.

## Tables

Tables deserve their own decision, because the same table can be stored three ways.

**Markdown.** A pipe table, as above. It is compact, language models read it well, and it survives being pasted into a prompt. It cannot express merged cells or a header that spans several columns.

**HTML.** `<table>` markup with `rowspan` and `colspan` represents merged and nested headers exactly. It costs more tokens (the units of text a model reads and is billed by) for the same content. Use it when your tables have multi-level headers, as financial statements often do.

**Records.** One record per row, or per cell, with the headers repeated: `Premium support, Year 2: 9,800 EUR per month.` Each record stands on its own, so it can be retrieved alone and still be understood, and the records can be loaded into a database for questions that need arithmetic (chapter 13). The cost is size, and the loss of the at-a-glance comparison across a row.

Whatever the form, keep empty cells explicit, keep the header with the data (a table split across two chunks leaves the second half as numbers without column names; chapter 6 returns to this), and keep the caption and unit attached, because "9,800" alone is not an answer.

**Table extraction**, recovering rows and columns from a page, is the least reliable part of parsing. Ruled tables like this one are the easy case. Borderless tables, tables that continue across pages, cells with wrapped text and numbers in brackets for negatives all cause errors, in every tool. Budget your checking effort accordingly.

## Parsing hard pages with a vision model

Some pages defeat rules and layout models alike: a scan of a table with handwritten amendments, a chart, a form with ticked boxes, a slide where the meaning is in the arrangement. A vision-capable model, a language model that accepts images as input, can be given a picture of the page and asked to transcribe it to Markdown with tables preserved. This often works where everything else fails, because the model uses the meaning of the content as well as its position.

It has costs and its own failure modes:

- **Price and speed.** Every page is a model call. As one reference point, Anthropic's documentation says its PDF input converts each page to an image and supplies the extracted text alongside it, and that a page image uses at most 1,568 tokens on top of the page's text (https://platform.claude.com/docs/en/build-with-claude/pdf-support, checked 13 December 2026). Add the output tokens for the transcription, which cost more. That is cheap for a few hundred hard pages and a budget line for ten million, and it takes seconds per page against milliseconds for text-layer extraction.
- **Plausible errors.** A rule-based parser fails visibly, with garbage. A model fails with fluent text: it can drop a row of a long table, "correct" a number it finds unlikely, summarise a dense paragraph instead of transcribing it, or fill an empty cell with a value. These errors look right, which makes them the most expensive kind in legal and financial work.

The sensible pattern is routing: parse with the cheap method, run the quality checks, and send only the pages that fail to the vision model. Then verify what comes back with something independent of the model, for example by checking that every number in the transcription also appears in the page's text layer or OCR output.

## Other formats

PDF is the hard case. The other common formats carry more structure, and the job is mostly to keep it.

- **HTML** marks headings, paragraphs, lists and tables explicitly. The work is removing what is not content (navigation, cookie banners, scripts, footers) and keeping `<h1>` to `<h6>`, `<table>` and link targets. Pages that build their content with JavaScript have to be rendered in a browser first. Exercise 4 converts an HTML fee table with the standard library.
- **Word files** (`.docx`) store paragraphs with named styles, so "Heading 2" is a fact in the file, and tables are real tables. Watch for tracked changes and comments: deleted text is still in the file, and whether to include it is a decision someone has to make deliberately, especially for contracts.
- **Slides** are short text boxes whose order on the slide is not reliable. Speaker notes often hold the actual content. Keep the slide number and title as the section.
- **Email** has headers worth keeping as metadata (sender, date, subject), quoted earlier messages to strip (or every reply duplicates the thread), signatures to drop, and attachments, each a document to parse in its own right.

Convert every format into the same internal shape: a list of elements with kind, text and provenance. Everything after parsing then has one input format.

## Metadata to capture at parse time

Parse time is the only point where you hold the whole original document. Anything you do not record now is expensive or impossible to reconstruct later. The parser above records:

- **Document level:** a stable document id (the contract number), the title, the effective date, the source file name and a hash of the file, the page count, and the parser's name and version.
- **Element level:** the page number, the clause number, and the **section path**: the chain of headings above the element, such as `Schedule 1: Fees` or, in a deeper document, `Part II > 4. Fees and payment > 4.2`.

Together these are **provenance metadata**: the information that says where a piece of text came from. It has three users. Citations need it: Lexa must show "MSA-2026-0417, 8. Termination, clause 8.1, page 1" and open the PDF at that page, and chapter 10 builds on exactly these fields. Filtering needs it: "only contracts effective after January 2026" is a metadata filter (chapter 4), not a text search. Chunking needs it: chapter 6 prepends the title and section path to each chunk so that a clause can be found by a question that names the contract.

Decide early what "page" means for an element that crosses a page break, as clause 8.2 does. This parser records the page where an element starts; for exact highlighting you would store a page and bounding box for each part.

## Checking parse quality before indexing

The naive output failed in ways you could see, once you read it. With 5,000 contracts nobody reads the output. You need checks that run on every document, and a deeper check on a sample. `ch05/quality_check.py` has both.

`structure_checks` needs no answer key, so it can run on everything. It uses what you know about the document family: contracts have numbered clauses that go up, and each belongs under the heading with its section number.

```python
_CLAUSE = re.compile(r"(?<![\d.])(\d{1,2}\.\d{1,2}) (?=[A-Z])")

def clause_numbers(text: str) -> list[str]:
    """Clause numbers in the order they appear: "4.2 The Supplier..." counts, "99.5 percent" does not."""
    return _CLAUSE.findall(text)

def structure_checks(text: str) -> dict[str, object]:
    found = clause_numbers(text)
    out_of_order = sum(1 for a, b in zip(found, found[1:]) if _key(b) <= _key(a))
    lines = [re.sub(r"\d+", "#", line.strip()) for line in text.splitlines() if len(line.strip()) > 15]
    repeated = [line for line, count in Counter(lines).items() if count > 1 and not line.startswith("|")]
    return {
        "clause numbers found": len(found),
        "clause numbers out of order": out_of_order,
        "repeated lines (header or footer)": len(repeated),
        "clauses under the wrong heading": wrong_heading(text),
        "words hyphenated across lines": len(re.findall(r"[a-z]-\n", text)),
        "digit glued to a word": len(re.findall(r"\b\d+[A-Za-z]{3,}\b|\b[A-Za-z]{3,}\d+\b", text)),
        "tables found": len(markdown_tables(text)),
    }
```

`key_checks` compares the parse with a hand-made answer key: every clause must appear as one unbroken passage, and every table cell must be in the right row and column. Here the key is `contract.py`. In practice someone transcribes a sample of real documents by hand, 20 to 50 chosen to cover each template and each difficulty (scans, long tables, multi-column), and that sample becomes a regression test for the parser.

```text
$ python -m ch05.quality_check
== naive (pypdf)
  clause numbers found                     20
  clause numbers out of order              6
  repeated lines (header or footer)        2
  clauses under the wrong heading          20
  words hyphenated across lines            1
  digit glued to a word                    1
  tables found                             0
  clauses present                          20 of 20
  clauses intact (one unbroken passage)    4 of 20
  table cells in the right place           0 of 24
  footnote text present                    yes

== layout-aware
  clause numbers found                     20
  clause numbers out of order              0
  repeated lines (header or footer)        0
  clauses under the wrong heading          0
  words hyphenated across lines            0
  digit glued to a word                    0
  tables found                             1
  clauses present                          20 of 20
  clauses intact (one unbroken passage)    20 of 20
  table cells in the right place           24 of 24
  footnote text present                    yes
```

Look at the two "present" lines for the naive parse. All 20 clause numbers are present and the footnote text is present: a check that only asks "is the content there" passes. Only 4 of 20 clauses survive as an unbroken passage, and the checks on order and position say so. Check order and structure, not presence.

Two cheaper checks belong in every pipeline as well: characters per page (near zero means a scan that needs OCR), and the ratio of extracted text length to page count compared with the corpus average (a sudden drop means a parser failure on that file).

## Downstream: the fee question

Now the question from the start of the chapter. `ch05/fee_question.py` builds two small indexes from the same PDF, one from the naive text and one from the structured Markdown, and asks four fee questions against each. The text is cut into chunks, pieces small enough to retrieve (chapter 6), searched with the keyword index from chapter 2, and the top three chunks go to a reader.

The reader is a scripted model, `ch05/reader.py`, so the example runs offline and prints the same thing every time. It reads a fee row the way a careful reader would: find the row for the service, line its values up with the year columns. If the source is a Markdown table, the columns are explicit. If the source is a flattened line, the only alignment available is position: first number under the first year, second under the second. The numbers below illustrate the mechanism and are not a measurement of a real model.

```text
$ python -m ch05.fee_question
naive: 5 chunks    structured: 11 chunks

== naive
  Q: What is the monthly fee for Premium support in contract year 2?
  A: The monthly fee for Premium support in Year 2 is EUR 10,300. [MSA-2026-0417#w4]
     expected: EUR 9,800  ->  WRONG
  Q: What is the monthly fee for Premium support in contract year 3?
  A: I don't know.
     expected: EUR 10,300  ->  WRONG
  Q: What is the monthly fee for Implementation service in contract year 2?
  A: I don't know.
     expected: not provided  ->  WRONG
  Q: What is the monthly fee for Standard support in contract year 2?
  A: The monthly fee for Standard support in Year 2 is EUR 4,450. [MSA-2026-0417#w4]
     expected: EUR 4,450  ->  right
  1 of 4 right

== structured
  Q: What is the monthly fee for Premium support in contract year 2?
  A: The monthly fee for Premium support in Year 2 is EUR 9,800. [MSA-2026-0417#schedule-1-fees-1]
     expected: EUR 9,800  ->  right
  Q: What is the monthly fee for Premium support in contract year 3?
  A: The monthly fee for Premium support in Year 3 is EUR 10,300. [MSA-2026-0417#schedule-1-fees-1]
     expected: EUR 10,300  ->  right
  Q: What is the monthly fee for Implementation service in contract year 2?
  A: Implementation service is not provided in Year 2. [MSA-2026-0417#schedule-1-fees-1]
     expected: not provided  ->  right
  Q: What is the monthly fee for Standard support in contract year 2?
  A: The monthly fee for Standard support in Year 2 is EUR 4,450. [MSA-2026-0417#schedule-1-fees-1]
     expected: EUR 4,450  ->  right
  4 of 4 right
```

Retrieval worked in both cases: the chunk with the schedule was found and cited, so every retrieval metric would report success. The row without empty cells (standard support) is answered correctly from the naive text, so a spot check on an ordinary row would pass. And the wrong answer cites the right passage: a lawyer who clicks through sees a page where 10,300 does appear in the premium support row.

A real model reads much better than the scripted one. It might notice that a row has two numbers under three columns and say it is unsure. It cannot recover which cell was empty, because the flattened text does not say.

## A pipeline you can re-run

You will parse your corpus more than once. A parser release fixes borderless tables, you add OCR for scanned annexes, or the check above finds a template your rules mishandle. Design for that from the first day:

- **Keep the raw files, unchanged.** They are the source of truth. Parsed output is derived data that you can always rebuild.
- **Store the parsed output**, as structured elements, between parsing and chunking. Then a change to chunking (chapter 6) does not require re-parsing, and you can inspect and diff what the parser produced.
- **Record what produced each parse:** the hash of the source file, the parser's name and its version. A document needs re-parsing when the file's hash changes or the parser's version does, and not otherwise.
- **Gate on the checks.** A parse that fails the structure checks is stored and flagged, and is not indexed. It goes to a fallback parser or to a person.

`ch05/pipeline.py` is that logic in 30 lines:

```python
def ingest(source: Path, parser: Parser, store: Path) -> str:
    """Parse `source` into `store` unless an up-to-date parse is already there. Returns what happened."""
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    record_path = store / f"{source.stem}.record.json"
    wanted = {"source_sha256": digest, "parser": parser.name, "parser_version": parser.version}
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if all(record.get(key) == value for key, value in wanted.items()):
            return "skipped (file and parser unchanged)"
    text, structured = parser.run(source)
    ok = passes(text)
    (store / f"{source.stem}.parsed.json").write_text(json.dumps({"text": text, **structured}, indent=1))
    record_path.write_text(json.dumps({**wanted, "passed_checks": ok}, indent=1))
    return f"parsed with {parser.name} v{parser.version}: " + ("passed checks" if ok else "FAILED checks, held back from indexing")
```

```text
$ python -m ch05.pipeline
run 1: parsed with pypdf-plain v1: FAILED checks, held back from indexing
run 2: skipped (file and parser unchanged)
run 3: parsed with layout v2: passed checks
run 4: skipped (file and parser unchanged)
record: {'source_sha256': '475d8069546004ec9a737d8d9152f6400e6c83294a598f5936cbe9a93fa9df9e', 'parser': 'layout', 'parser_version': '2', 'passed_checks': True}
```

Re-parsing has a downstream cost: new text means new chunks, new embeddings and possibly new chunk ids (chapter 6), and chapter 14 covers re-indexing a live system without downtime. Before upgrading a parser, run the old and new versions over your hand-checked sample and compare the check results; an upgrade that fixes tables can break reading order.

## Tool walkthrough: Docling

Docling is an open-source document conversion library, started at IBM Research in Zurich and now hosted by the LF AI & Data Foundation, that runs on your own machine. It uses a trained layout model to find the regions of each page (title, section header, text, list item, table, footnote, page header and footer) and a second model to recover table structure, and it reads PDF, Word, slides, HTML and images into one document representation that exports to Markdown, HTML or JSON. It replaces `layout_parse.py`, and it is not limited to one document family.

The basic call, from the quickstart at https://docling-project.github.io/docling/getting_started/quickstart/ (checked 13 December 2026), is all `ch05/docling_parse.py` needs:

```python
from docling.document_converter import DocumentConverter

def docling_markdown(path: Path = PDF) -> str:
    result = DocumentConverter().convert(str(path))
    return result.document.export_to_markdown()
```

I installed Docling 2.158.0 in a virtual environment and ran this on the contract PDF. The install is large because it brings PyTorch, and the first run downloaded the models; that first run took 27 seconds on a laptop without a GPU. This is its real output, with the middle sections removed for length:

```text
$ python -m ch05.docling_parse
## MASTER SERVICES AGREEMENT

This Master Services Agreement (the Agreement) is made on 1 March 2026 between Brightwater Systems Ltd (the Supplier) and Halden Logistics AB (the Customer).

## 1. Definitions

## 5. Service levels

- 1.1 Services means the hosted route-planning platform and the support services described in Schedule 1.
- 1.2 Contract Year means each period of twelve months starting on the Effective Date or on an anniversary of it.
...
## 4. Fees and payment

- 4.1 The Customer shall pay the fees set out in Schedule 1.
- 4.2 The Supplier shall invoice monthly in advance. Each invoice is payable within thirty (30) days of its date.
- 4.3 Interest on overdue amounts accrues at 8 percent per year above the reference rate.
- 5.1 The Supplier shall keep the platform available 99.5 percent of each calendar month, excluding planned maintenance.
- 5.2 If availability falls below that level the Customer is entitled to a service credit of 5 percent of the monthly platform fee.

## 6. Confidentiality
...
## Schedule 1: Fees

Monthly fees in EUR, by Contract Year. A blank cell means the service is not provided in that year.

| Service                 | Year 1   |   Year 2 |   Year 3 |
|-------------------------|----------|----------|----------|
| Platform licence        | 1 6,500  |    6,900 |    7,300 |
| Standard support        | 4,200    |    4,450 |    4,700 |
| Premium support         |          |    9,800 |   10,300 |
| Implementation service  | 2,400    |          |          |
| Additional depot (each) | 350      |      350 |      375 |

1 Fees exclude value added tax. From Year 2 the fees in this Schedule are the maximum the Supplier may charge.

## 9. Governing law

9.1 This Agreement is governed by the laws of Sweden. The courts of Stockholm have exclusive jurisdiction.
```

With no rules written for this contract, Docling removed the headers and footers, read the columns apart, joined the hyphenated word, and recovered the table with every empty cell in place. The fee question would be answered correctly from this.

It is also not perfect, and the errors are instructive. The heading "5. Service levels" has been lifted from the top of the right column and placed directly after "1. Definitions", so clauses 5.1 and 5.2 now sit under "4. Fees and payment". Section 9 comes after the schedule. And the footnote marker has been read into its cell as `1 6,500`. The quality check from this chapter, run on Docling's output with `ch05/docling_check.py`, reports exactly these:

```text
$ python -m ch05.docling_check
== Docling
  clause numbers found                     20
  clause numbers out of order              0
  repeated lines (header or footer)        0
  clauses under the wrong heading          4
  words hyphenated across lines            0
  digit glued to a word                    0
  tables found                             1
  clauses present                          20 of 20
  clauses intact (one unbroken passage)    19 of 20
  table cells in the right place           23 of 24
  footnote text present                    yes
  passes the gate: False
```

A misplaced heading matters for Lexa: a clause filed under the wrong section gets the wrong section path, and so the wrong citation. This result is for one synthetic PDF and one version of the tool, and is not a verdict on Docling. The point is the method: a trained parser gets you most of the way on documents you wrote no rules for, the check tells you which documents need a second look, and the answer key lets you compare parsers and versions with numbers. Docling does more than this walkthrough used. Its documentation lists OCR for scanned PDFs and images and a lossless JSON export (https://docling-project.github.io/docling/, checked 13 December 2026). In the run above, `result.document.export_to_dict()` gave each text element a label such as `section_header` and a `prov` entry with its page number and bounding box, which is what you would store for provenance.

Alternatives: hosted parsing services such as LlamaParse, Azure AI Document Intelligence and Amazon Textract do the same job as an API call, which removes the operations work and sends your documents to a third party. A model provider's PDF input (Anthropic's and OpenAI's APIs accept a PDF directly in a request) skips the separate parsing step for question answering over a few documents, at the per-page cost described earlier; it does not give you stored, checked text to index.

## Common mistakes

- **Judging the parser by eye on one easy document.** The naive output contains every word. Read a sample as sentences, and run checks on order and structure.
- **Checking presence instead of position.** "All clause numbers found" and "all amounts found" pass on scrambled text. Check order, adjacency and table cells.
- **Flattening tables.** A table as a run of words loses empty cells and column meaning permanently. Keep rows and columns, and keep the header and unit with the data.
- **Indexing scanned pages as empty.** No text layer raises no error. Count characters per page and route low counts to OCR.
- **Dropping provenance.** If the page number and section path are not captured at parse time, citations cannot be added later without re-parsing everything.
- **Throwing away the raw files or the parser version.** Then you cannot re-run when the parser improves, and cannot say which answers came from which parse.
- **Trusting a vision model's transcription unchecked.** Its errors are fluent. Verify numbers against an independent extraction.

## Summary

Parsing turns files into text plus structure, and it bounds the quality of the whole system. A PDF stores positioned characters, with no paragraphs, columns or tables, so naive extraction can interleave columns, repeat headers and footers inside sentences, split hyphenated words, attach footnote markers to the wrong token and flatten tables. Scanned pages have no text at all until OCR is run, and OCR adds character-level errors that matter most in numbers and identifiers.

Layout-aware parsing rebuilds structure from positions and fonts, by rules for a known template or with a trained layout model for mixed documents. Tables should stay tables (Markdown, HTML or records) with empty cells explicit. Vision-capable models handle the hardest pages at a per-page cost and with errors that look correct. At parse time, record the document id, title, date, page and section path for every element, because citations and filters depend on them.

In the Lexa case every word survived naive extraction, retrieval found the right chunk, and the answer was still wrong, because an empty table cell had disappeared. Structure checks on every document and an answer key for a sample catch this before indexing. Keep raw files, store parsed output with the parser version, and gate indexing on the checks, so the step can be run again.

## Terms introduced

- **parsing**: turning a source file (PDF, Word, HTML and so on) into text plus its structure, as the first step of ingestion.
- **text layer**: the characters stored in a PDF's drawing instructions, which can be extracted without looking at the page as an image.
- **reading order**: the order in which a person would read the text on a page, which a parser has to reconstruct from positions.
- **OCR**: optical character recognition, producing text and positions from an image of a page.
- **layout-aware parsing**: parsing that uses the position and appearance of text on the page to recover columns, headings, paragraphs, tables and footnotes.
- **table extraction**: recovering a table's rows, columns and cells, including empty cells, from a page.
- **document structure**: the organisation of a document into title, heading hierarchy, paragraphs, lists, tables and footnotes.
- **section path**: the chain of headings above a piece of text, such as "Schedule 1: Fees" or "Part II > 4. Fees and payment".
- **provenance metadata**: the recorded origin of a piece of text (document id, version, page, section path, parser) that citations and filters rely on.

## Interview questions

**1. Your RAG system gives wrong answers about figures in PDF tables, although retrieval metrics look good. Where do you look first?**

At the parsed text of the chunks that were retrieved, before anything else. Good retrieval metrics mean the right chunk was found; they say nothing about whether the chunk's text is right. Flattened tables are the usual cause: cell values lose their row and column, and empty or merged cells shift everything. I would compare the chunk text with the page, then fix table extraction so tables are kept as Markdown, HTML or records, and add a check on table cells against a hand-made sample.

**2. Why is extracting text from a PDF harder than reading a text file?**

A PDF stores instructions to paint characters at coordinates. It has no paragraphs, columns, headings or tables, and the characters need not be stored in reading order. The parser must infer reading order and structure from positions and fonts. Multi-column pages, repeated headers and footers, hyphenation at line ends, footnotes and tables all go wrong when it infers badly, and a scanned PDF has no characters at all until OCR is run.

**3. How would you check parse quality across 100,000 documents?**

In two layers. Automatic checks with no answer key on every document: characters per page to detect scans, repeated lines that indicate surviving headers, hyphens at line ends, numbering sequences in order, glued digits, whether tables were found where table-like text exists. Then a hand-transcribed sample of a few dozen documents, covering every template and difficulty, with exact checks on passages and table cells; this sample is a regression test run on every parser change. Documents that fail the automatic checks are held back from indexing and routed to a fallback parser or review.

**4. When would you use a vision-capable model to parse documents, and what are the risks?**

For pages where cheaper methods fail the checks: poor scans, complex or borderless tables, forms, charts and slides. The risks are cost and latency per page, variation between runs, and errors that are fluent and plausible: dropped rows, altered numbers, summarising instead of transcribing, filled-in empty cells. I would route only failing pages to it and verify the output against an independent extraction, particularly the numbers.

**5. What metadata do you capture at parse time, and why then?**

Document id, title, date, source file hash, parser name and version, and for every element the page number and section path, plus clause numbers where they exist. Parse time is when the whole original is in hand, and these fields cannot be rebuilt from chunks later. Citations need page and section, filtering needs dates and document types, chunking uses the title and section path to give a chunk context, and the file hash and parser version decide what must be re-parsed.

**6. How should a table be represented for retrieval?**

It depends on the table and the questions. Markdown is compact and models read it well; HTML is needed for merged or multi-level headers; records, one per row or cell with headers repeated, are best when single values are retrieved on their own or loaded into a database. In all cases keep empty cells explicit, keep headers and units with the data, and never split a table from its header row when chunking.

**7. A new parser version is released that handles tables better. How do you roll it out?**

Run old and new over the hand-checked sample and compare check results, because an improvement in one area can regress another. If it is better, re-parse from the stored raw files; the record of source hash and parser version per document shows what is outdated. Then re-chunk and re-embed what changed, with chunk ids that stay stable where the text did not change, build the new index beside the old one and switch over, so that stored citations do not break.

**8. How do you handle PDFs that mix digital pages and scanned pages?**

Decide per page, not per file. Extract the text layer, and for any page with almost no characters that is not blank, run OCR. Record for each page which path produced its text. Validate numbers and identifiers from OCR pages more strictly, since character confusions such as O for 0 concentrate there, and include scanned pages in the hand-checked sample.

## Exercises

Solutions are in `code/ch05/solutions/`. Run them from the `code/` folder, for example `python -m ch05.solutions.ex1_layout_mode`.

1. **Layout mode.** Extract the contract with pypdf's `extraction_mode="layout"` and run `quality_check.report` on the result. Then write a function that cuts each line at the wide run of spaces between the columns and emits the left halves before the right halves. Which checks improve, and which cannot improve without font information or ruling lines? Solution: `ex1_layout_mode.py`.
2. **Table as records.** Convert the parsed fee table into one record per cell, each a self-contained sentence with the service, the year and the fee, and with empty cells as explicit "not provided" records. Answer the premium support question from the records. Solution: `ex2_table_records.py`.
3. **Provenance.** For every clause and for the fee table, print the citation a lawyer would see: document id, section path, clause number and page. Which clause crosses the page break, and which page does the parser record for it? Solution: `ex3_provenance.py`.
4. **HTML.** Using only the standard library's `html.parser`, convert a small HTML page containing a heading, a paragraph and the fee table (with an empty cell) into Markdown, dropping the navigation, script and footer. Check that the empty cell survives. Solution: `ex4_html_table.py`.
