"""The codebase Buildr edits in this chapter: a studio-bookings web app.

`project_files()` returns {relative path: text} for about 30 files. A few are
written by hand (pricing, checkout, the tests); the rest are generated from
templates so that the project has the bulk of a real one without thousands of
lines in this file. Everything is deterministic, and the tests really run.
"""

from __future__ import annotations

RESOURCES: dict[str, tuple[str, tuple[str, ...]]] = {
    # plural name: (singular, required fields)
    "bookings": ("booking", ("member_id", "class_id", "seats")),
    "members": ("member", ("name", "email", "plan")),
    "classes": ("session", ("title", "instructor_id", "room_id", "starts_at", "capacity")),
    "passes": ("pass", ("member_id", "kind", "remaining")),
    "instructors": ("instructor", ("name", "email", "specialty")),
    "rooms": ("room", ("name", "capacity", "floor")),
    "studios": ("studio", ("name", "city", "timezone")),
    "waitlist": ("entry", ("member_id", "class_id", "position")),
    "payments": ("payment", ("order_id", "method", "amount_cents")),
    "invoices": ("invoice", ("member_id", "period", "amount_cents")),
    "reviews": ("review", ("member_id", "class_id", "stars")),
    "notices": ("notice", ("title", "body", "audience")),
}

DB = '''"""A tiny in-memory store. One dict of rows per table."""

from __future__ import annotations

import logging

log = logging.getLogger("studio.db")

TABLES: dict[str, dict[int, dict]] = {}


def reset() -> None:
    """Empty every table. Tests call this before each test."""
    TABLES.clear()


def insert(table: str, row: dict) -> dict:
    rows = TABLES.setdefault(table, {})
    row = {**row, "id": len(rows) + 1}
    rows[row["id"]] = row
    log.debug("insert %s id=%d fields=%s", table, row["id"], ",".join(sorted(row)))
    return row


def get(table: str, item_id: int) -> dict | None:
    row = TABLES.get(table, {}).get(item_id)
    log.debug("get %s id=%s -> %s", table, item_id, "hit" if row else "miss")
    return row


def all(table: str) -> list[dict]:
    rows = list(TABLES.get(table, {}).values())
    log.debug("scan %s -> %d rows", table, len(rows))
    return rows


def update(table: str, item_id: int, changes: dict) -> dict | None:
    row = TABLES.get(table, {}).get(item_id)
    if row is None:
        log.debug("update %s id=%s -> miss", table, item_id)
        return None
    row.update(changes)
    log.debug("update %s id=%s fields=%s", table, item_id, ",".join(sorted(changes)))
    return row


def delete(table: str, item_id: int) -> bool:
    found = TABLES.get(table, {}).pop(item_id, None) is not None
    log.debug("delete %s id=%s -> %s", table, item_id, "ok" if found else "miss")
    return found
'''

PRICING = '''"""Prices and totals. All money is integer cents."""

from __future__ import annotations

import logging

log = logging.getLogger("studio.pricing")

PRICE_CENTS = {"drop_in": 1999, "intro": 1200, "workshop": 4500, "ten_pass": 16000}
TAX_BASIS_POINTS = 825  # 8.25%


def subtotal(lines: list[dict]) -> int:
    """Sum of price x quantity for every line, in cents."""
    amount = 0
    for line in lines:
        amount += PRICE_CENTS[line["kind"]] * line["qty"]
    log.debug("subtotal lines=%d -> %d", len(lines), amount)
    return amount


def tax(amount_cents: int) -> int:
    """Sales tax on an amount, rounded down to a whole cent."""
    return amount_cents * TAX_BASIS_POINTS // 10000


def total(lines: list[dict]) -> int:
    """What the customer pays for these lines, tax included, in cents."""
    amount = subtotal(lines)
    return amount + tax(amount)


def format_cents(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02d}"
'''

CHECKOUT = '''"""Checkout endpoint: price a basket and record the order."""

from __future__ import annotations

import logging

from app import db, pricing

log = logging.getLogger("studio.routes.checkout")


def _validate(payload: dict) -> list[str]:
    problems = []
    lines = payload.get("lines") or []
    if not lines:
        problems.append("lines must not be empty")
    for i, line in enumerate(lines):
        if line.get("kind") not in pricing.PRICE_CENTS:
            problems.append(f"lines[{i}].kind is not a product")
        if not isinstance(line.get("qty"), int) or line["qty"] < 1:
            problems.append(f"lines[{i}].qty must be a positive integer")
    if not payload.get("member_id"):
        problems.append("member_id is required")
    return problems


def checkout(payload: dict) -> dict:
    """POST /checkout: returns the order with its total in cents."""
    problems = _validate(payload)
    if problems:
        log.debug("checkout rejected: %s", "; ".join(problems))
        return {"status": 422, "errors": problems}
    amount = pricing.total(payload["lines"])
    order = db.insert("orders", {"member_id": payload["member_id"], "lines": payload["lines"], "total_cents": amount})
    log.debug("checkout order=%d total=%d", order["id"], amount)
    return {"status": 201, "order_id": order["id"], "total_cents": amount, "total": pricing.format_cents(amount)}
'''

ROUTE_TEMPLATE = '''"""{Plural} endpoints."""

from __future__ import annotations

import logging

from app import db

log = logging.getLogger("studio.routes.{plural}")

REQUIRED = {fields!r}
PAGE_SIZE = 25


def _validate(payload: dict, partial: bool = False) -> list[str]:
    """Problems with a {singular} payload. `partial` skips the required check."""
    problems = []
    for field in REQUIRED:
        if not partial and payload.get(field) in (None, ""):
            problems.append(f"{{field}} is required")
    for field in payload:
        if field not in REQUIRED:
            problems.append(f"{{field}} is not a field of {singular}")
    return problems


def list_{plural}(query: dict | None = None, page: int = 1) -> dict:
    """GET /{plural}: every {singular}, filtered by exact field match, paginated."""
    rows = db.all("{plural}")
    for key, value in (query or {{}}).items():
        rows = [row for row in rows if str(row.get(key)) == str(value)]
    start = (page - 1) * PAGE_SIZE
    log.debug("list {plural} page=%d -> %d of %d", page, len(rows[start:start + PAGE_SIZE]), len(rows))
    return {{"status": 200, "items": rows[start:start + PAGE_SIZE], "count": len(rows), "page": page}}


def get_{singular}(item_id: int) -> dict:
    """GET /{plural}/<id>."""
    row = db.get("{plural}", item_id)
    if row is None:
        return {{"status": 404, "errors": [f"no {singular} with id {{item_id}}"]}}
    return {{"status": 200, "item": row}}


def create_{singular}(payload: dict) -> dict:
    """POST /{plural}."""
    problems = _validate(payload)
    if problems:
        log.debug("create {singular} rejected: %s", "; ".join(problems))
        return {{"status": 422, "errors": problems}}
    row = db.insert("{plural}", dict(payload))
    return {{"status": 201, "item": row}}


def update_{singular}(item_id: int, payload: dict) -> dict:
    """PATCH /{plural}/<id>: change some fields."""
    problems = _validate(payload, partial=True)
    if problems:
        return {{"status": 422, "errors": problems}}
    row = db.update("{plural}", item_id, dict(payload))
    if row is None:
        return {{"status": 404, "errors": [f"no {singular} with id {{item_id}}"]}}
    return {{"status": 200, "item": row}}


def delete_{singular}(item_id: int) -> dict:
    """DELETE /{plural}/<id>."""
    if not db.delete("{plural}", item_id):
        return {{"status": 404, "errors": [f"no {singular} with id {{item_id}}"]}}
    return {{"status": 204}}
'''

TEST_PRICING = '''from app import pricing


def test_subtotal_multiplies_price_by_quantity():
    assert pricing.subtotal([{"kind": "drop_in", "qty": 2}, {"kind": "intro", "qty": 1}]) == 5198


def test_tax_rounds_down_to_a_cent():
    assert pricing.tax(1999) == 164


def test_total_adds_tax():
    assert pricing.total([{"kind": "drop_in", "qty": 1}]) == 2163


def test_format_cents_pads_two_digits():
    assert pricing.format_cents(2105) == "$21.05"
'''

TEST_CHECKOUT = '''from app.routes.checkout import checkout

BASKET = {"member_id": 7, "lines": [{"kind": "drop_in", "qty": 1}, {"kind": "workshop", "qty": 1}]}


def test_checkout_returns_total_in_cents():
    reply = checkout(BASKET)
    assert reply["status"] == 201
    assert reply["total_cents"] == 7035


def test_checkout_formats_total():
    assert checkout(BASKET)["total"] == "$70.35"


def test_checkout_rejects_empty_basket():
    assert checkout({"member_id": 7, "lines": []})["status"] == 422


def test_checkout_rejects_unknown_product():
    reply = checkout({"member_id": 7, "lines": [{"kind": "sauna", "qty": 1}]})
    assert reply["errors"] == ["lines[0].kind is not a product"]
'''

TEST_ROUTE_TEMPLATE = '''

def test_create_and_get_{singular}():
    created = {plural}.create_{singular}({sample!r})
    assert created["status"] == 201
    assert {plural}.get_{singular}(created["item"]["id"])["item"] == created["item"]


def test_create_{singular}_requires_fields():
    reply = {plural}.create_{singular}({{}})
    assert reply["status"] == 422
    assert len(reply["errors"]) == {n_fields}


def test_update_and_delete_{singular}():
    item_id = {plural}.create_{singular}({sample!r})["item"]["id"]
    assert {plural}.update_{singular}(item_id, {{{first!r}: 2}})["status"] == 200
    assert {plural}.delete_{singular}(item_id)["status"] == 204
    assert {plural}.get_{singular}(item_id)["status"] == 404


def test_list_{plural}_filters():
    {plural}.create_{singular}({sample!r})
    assert {plural}.list_{plural}({{{first!r}: 1}})["count"] == 1
    assert {plural}.list_{plural}({{{first!r}: 99}})["count"] == 0
'''

# The project's own test command. Its output has no timings and no absolute
# paths, so a run prints the same text on every machine.
RUN_TESTS = '''"""Run every test in tests/ and print a verbose log. `python run_tests.py`"""

import importlib
import logging
import pathlib
import sys
import traceback

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))


class Indented(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        print(f"    {record.levelname} {record.name}: {record.getMessage()}")


logging.basicConfig(level=logging.DEBUG, handlers=[Indented()])
passed = failed = 0
for path in sorted((ROOT / "tests").glob("test_*.py")):
    try:
        module = importlib.import_module(f"tests.{path.stem}")
    except Exception as exc:
        failed += 1
        print(f"tests/{path.name} could not be imported\\n  FAILED {type(exc).__name__}: {exc}")
        continue
    for name in [n for n in vars(module) if n.startswith("test_")]:
        print(f"tests/{path.name}::{name}")
        from app import db

        db.reset()
        try:
            getattr(module, name)()
        except Exception as exc:
            failed += 1
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            where = pathlib.Path(frame.filename).relative_to(ROOT)
            message = str(exc) or frame.line
            print(f"  FAILED {type(exc).__name__}: {message}")
            print(f"    at {where}:{frame.lineno} in {frame.name}: {frame.line}")
        else:
            passed += 1
            print("  PASSED")
print(f"{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
'''

README = """# Studio Bookings

A booking and checkout app for a yoga studio. Members book classes, buy passes
and pay at checkout.

- `app/server.py` maps URLs to handlers in `app/routes/`.
- `app/pricing.py` owns every price calculation.
- `app/db.py` is the store. `app/models.py` describes the rows.
- `app/templates/` and `app/static/` are the front end.
- `python run_tests.py` runs the tests. `docs/` has the team's conventions.
"""

CONVENTIONS = """# Conventions

## Money
- Store and compute money as integer cents. The column suffix is `_cents`.
- Format for display only at the edge, with `pricing.format_cents`.
- Tax is computed in basis points and rounded down to a whole cent.

## Handlers
- A handler takes plain dicts and returns a dict with a `status` key.
- Validation problems return 422 with an `errors` list of plain sentences.
- A missing row returns 404. Never raise out of a handler.
- Log with the module logger at DEBUG. Do not print.

## Naming
- Route modules are plural (`bookings.py`); handlers are `verb_noun`.
- Tests live in `tests/test_<module>.py` and are plain functions with asserts.

## Changes
- Keep the public signature of anything in `pricing.py`; other teams import it.
- Every behaviour change comes with a test in the same change.
"""

DEPLOY = """# Deploying

1. Merge to `main`. CI runs `python run_tests.py` and the linter.
2. CI builds the image `studio-bookings:<git sha>` and pushes it to the registry.
3. The staging environment picks up the new image within two minutes.
4. Check the staging smoke page at `/healthz` and the checkout flow by hand.
5. Promote to production from the deploy dashboard. Promotion is manual.
6. Watch the error-rate panel for ten minutes. Roll back from the same dashboard.

## Environment variables
| Name | Purpose |
| --- | --- |
| `STUDIO_ENV` | `dev`, `staging` or `prod` |
| `STUDIO_DB_URL` | connection string for the store |
| `STUDIO_PAYMENTS_KEY` | key for the payments provider; never log it |
| `STUDIO_LOG_LEVEL` | `DEBUG` in dev, `INFO` elsewhere |

## Rollbacks
Roll back by promoting the previous image. Database changes must be backward
compatible for one release so that a rollback never needs a schema change.

## On call
The on-call engineer owns deploys during their shift. Do not deploy after 4 pm
on a Friday. Incidents are written up within two working days.
"""

STYLE = """# Front-end style guide

## Layout
- One column under 720px, two columns above. The max content width is 960px.
- Spacing uses the 4px scale: 4, 8, 12, 16, 24, 32, 48.
- Every form field has a visible label above it. Placeholders are not labels.

## Colour
- Primary actions use `--accent`. Destructive actions use `--danger`.
- Text is `--ink` on `--paper`. Muted text is `--ink-muted`.
- Never encode meaning in colour alone: pair it with an icon or a word.

## Components
- Buttons: `.button`, with `.button--primary`, `.button--quiet`, `.button--danger`.
- Cards: `.card` with an optional `.card__title` and `.card__actions`.
- Forms: `.field` wraps a label and an input; errors go in `.field__error`.
- Tables: `.table`; numeric columns are right-aligned with `.table__num`.

## Class names
Block, element, modifier: `.block__element--modifier`. No ids for styling.
Do not add a new colour or spacing value without adding a variable for it.

## Accessibility
All interactive elements are reachable by keyboard and have a focus ring.
Images have alt text. Error messages are linked to fields with `aria-describedby`.
"""

TEMPLATES = {
    "base.html": """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{{ title }} · Studio Bookings</title>
  <link rel="stylesheet" href="/static/styles.css">
</head>
<body>
  <header class="site-header">
    <a class="site-header__brand" href="/">Studio Bookings</a>
    <nav class="site-nav">
      <a class="site-nav__link" href="/schedule">Schedule</a>
      <a class="site-nav__link" href="/passes">Passes</a>
      <a class="site-nav__link" href="/account">Account</a>
    </nav>
  </header>
  <main class="page">{{ content }}</main>
  <footer class="site-footer">Prices include sales tax where shown.</footer>
</body>
</html>
""",
    "checkout.html": """<section class="card checkout">
  <h1 class="card__title">Checkout</h1>
  <table class="table checkout__lines">
    <thead><tr><th>Item</th><th class="table__num">Qty</th><th class="table__num">Price</th></tr></thead>
    <tbody>{{ lines }}</tbody>
  </table>
  <form class="checkout__form" method="post" action="/checkout">
    <div class="field">
      <label class="field__label" for="member_id">Member number</label>
      <input class="field__input" id="member_id" name="member_id" inputmode="numeric" required>
    </div>
    <p class="checkout__total">Total <strong>{{ total }}</strong></p>
    <button class="button button--primary" type="submit">Pay now</button>
  </form>
</section>
""",
    "receipt.html": """<section class="card receipt">
  <h1 class="card__title">Thanks, you're booked</h1>
  <p class="receipt__order">Order {{ order_id }}</p>
  <table class="table receipt__lines">
    <tbody>{{ lines }}</tbody>
    <tfoot>
      <tr><td>Tax</td><td class="table__num">{{ tax }}</td></tr>
      <tr><td>Total</td><td class="table__num">{{ total }}</td></tr>
    </tfoot>
  </table>
  <a class="button button--quiet" href="/schedule">Back to the schedule</a>
</section>
""",
    "schedule.html": """<section class="schedule">
  <h1>This week</h1>
  <ul class="schedule__days">{{ days }}</ul>
  <p class="schedule__hint">Tap a class to book. You can cancel up to two hours before it starts.</p>
</section>
""",
}

SAMPLES = {
    "bookings": {"member_id": 1, "class_id": 4, "seats": 1},
    "members": {"name": 1, "email": "ana@example.com", "plan": "monthly"},
    "classes": {"title": 1, "instructor_id": 2, "room_id": 1, "starts_at": "2026-11-02T18:00", "capacity": 14},
    "passes": {"member_id": 1, "kind": "ten_pass", "remaining": 10},
    "instructors": {"name": 1, "email": "kai@example.com", "specialty": "vinyasa"},
    "rooms": {"name": 1, "capacity": 20, "floor": 2},
    "studios": {"name": 1, "city": "Austin", "timezone": "America/Chicago"},
    "waitlist": {"member_id": 1, "class_id": 4, "position": 3},
    "payments": {"order_id": 1, "method": "card", "amount_cents": 2163},
    "invoices": {"member_id": 1, "period": "2026-10", "amount_cents": 8900},
    "reviews": {"member_id": 1, "class_id": 4, "stars": 5},
    "notices": {"title": 1, "body": "Studio closed on the 26th.", "audience": "members"},
}


def _styles() -> str:
    """A stylesheet of realistic length: variables, then a block per component."""
    out = [":root {", "  --ink: #1d1d1f;", "  --ink-muted: #6b6b70;", "  --paper: #ffffff;", "  --accent: #2f6f4f;", "  --danger: #b3261e;", "}", ""]
    components = ["site-header", "site-nav", "site-footer", "page", "card", "button", "field", "table", "schedule", "checkout", "receipt", "badge", "modal", "toast"]
    for i, name in enumerate(components):
        pad = [4, 8, 12, 16, 24, 32][i % 6]
        out += [f".{name} {{", f"  padding: {pad}px {pad * 2}px;", "  color: var(--ink);", "  background: var(--paper);", "}", ""]
        for element in ("title", "body", "actions", "label"):
            out += [f".{name}__{element} {{", f"  margin: 0 0 {pad}px;", f"  font-size: {14 + i % 4 * 2}px;", "  line-height: 1.4;", "}", ""]
        for modifier, colour in (("primary", "--accent"), ("quiet", "--ink-muted"), ("danger", "--danger")):
            out += [f".{name}--{modifier} {{", f"  border-color: var({colour});", f"  color: var({colour});", "}", ""]
        out += ["@media (min-width: 720px) {", f"  .{name} {{ padding: {pad * 2}px {pad * 3}px; }}", "}", ""]
    out += [".checkout__total {", "  text-align: right;", "  font-size: 18px;", "}", ""]
    return "\n".join(out)


def _server() -> str:
    lines = ['"""URL routing: (method, path pattern) -> handler."""', "", "from __future__ import annotations", ""]
    lines += [f"from app.routes import {plural}" for plural in RESOURCES] + ["from app.routes.checkout import checkout", "", "ROUTES = ["]
    for plural, (singular, _) in RESOURCES.items():
        lines += [
            f'    ("GET", "/{plural}", {plural}.list_{plural}),',
            f'    ("POST", "/{plural}", {plural}.create_{singular}),',
            f'    ("GET", "/{plural}/<id>", {plural}.get_{singular}),',
            f'    ("PATCH", "/{plural}/<id>", {plural}.update_{singular}),',
            f'    ("DELETE", "/{plural}/<id>", {plural}.delete_{singular}),',
        ]
    lines += ['    ("POST", "/checkout", checkout),', "]", "", "", "def resolve(method: str, path: str):", '    """Find the handler for a request, or None."""']
    lines += ["    parts = path.strip('/').split('/')", "    pattern = '/' + parts[0] + ('/<id>' if len(parts) > 1 else '')"]
    lines += ["    for route_method, route_pattern, handler in ROUTES:", "        if (route_method, route_pattern) == (method, pattern):", "            return handler", "    return None", ""]
    return "\n".join(lines)


def _models() -> str:
    lines = ['"""Row shapes, for documentation and type checking."""', "", "from __future__ import annotations", "", "from dataclasses import dataclass", ""]
    for plural, (singular, fields) in RESOURCES.items():
        lines += ["", "@dataclass", f"class {singular.title()}:", f'    """One row of `{plural}`."""', "", "    id: int"]
        lines += [f"    {field}: {'int' if field.endswith(('_id', '_cents')) or field in ('seats', 'capacity', 'remaining', 'floor', 'position', 'stars') else 'str'}" for field in fields]
        lines += [""]
    lines += ["", "@dataclass", "class Order:", '    """One row of `orders`. Money is integer cents."""', "", "    id: int", "    member_id: int", "    lines: list", "    total_cents: int", ""]
    return "\n".join(lines)


def _api_doc() -> str:
    lines = ["# API reference", "", "All endpoints take and return JSON. Errors have an `errors` list.", ""]
    for plural, (singular, fields) in RESOURCES.items():
        lines += [f"## {plural.title()}", "", "| Method | Path | Purpose |", "| --- | --- | --- |"]
        lines += [f"| GET | `/{plural}` | List, filter by any field, 25 per page |", f"| POST | `/{plural}` | Create a {singular} |"]
        lines += [f"| GET | `/{plural}/<id>` | Fetch one {singular} |", f"| PATCH | `/{plural}/<id>` | Change fields of a {singular} |", f"| DELETE | `/{plural}/<id>` | Remove a {singular} |", ""]
        lines += [f"Required fields: {', '.join(f'`{f}`' for f in fields)}.", f"A {singular} that fails validation returns 422 with one sentence per problem.", ""]
    lines += ["## Checkout", "", "`POST /checkout` with `member_id` and `lines` (each `kind` and `qty`).", "Returns `order_id`, `total_cents` and a formatted `total`.", ""]
    return "\n".join(lines)


def _route_tests() -> str:
    out = ["from app.routes import " + ", ".join(RESOURCES)]
    for plural, (singular, fields) in RESOURCES.items():
        out.append(TEST_ROUTE_TEMPLATE.format(plural=plural, singular=singular, sample=SAMPLES[plural], n_fields=len(fields), first=fields[0]))
    return "".join(out)


def project_files() -> dict[str, str]:
    files = {
        "README.md": README,
        "run_tests.py": RUN_TESTS,
        "app/__init__.py": "",
        "app/db.py": DB,
        "app/models.py": _models(),
        "app/pricing.py": PRICING,
        "app/server.py": _server(),
        "app/routes/__init__.py": "",
        "app/routes/checkout.py": CHECKOUT,
        "app/static/styles.css": _styles(),
        "tests/__init__.py": "",
        "tests/test_pricing.py": TEST_PRICING,
        "tests/test_checkout.py": TEST_CHECKOUT,
        "tests/test_routes.py": _route_tests(),
        "docs/CONVENTIONS.md": CONVENTIONS,
        "docs/API.md": _api_doc(),
        "docs/DEPLOY.md": DEPLOY,
        "docs/STYLE.md": STYLE,
    }
    for plural, (singular, fields) in RESOURCES.items():
        files[f"app/routes/{plural}.py"] = ROUTE_TEMPLATE.format(plural=plural, Plural=plural.title(), singular=singular, fields=fields)
    for name, text in TEMPLATES.items():
        files[f"app/templates/{name}"] = text
    return files
