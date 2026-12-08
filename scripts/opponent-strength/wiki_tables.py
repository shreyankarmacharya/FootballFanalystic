"""Parse the final league table out of a saved Wikipedia parse-API JSON file.

Standard library only. Returns rows of
(position, team, played, points) exactly as printed on the page, plus any
footnote text so point deductions can be spotted.
"""
import json
import re
from html.parser import HTMLParser


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []      # list of tables; table = list of rows; row = list of cell texts
        self._stack = []      # nested table depth
        self._row = None
        self._cell = None
        self._skip = 0        # inside <sup>/<style> we drop text (footnote markers)

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._stack.append([])
        elif tag == "tr" and self._stack:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag in ("sup", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("sup", "style") and self._skip:
            self._skip -= 1
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(re.sub(r"\s+", " ", "".join(self._cell)).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None and self._stack:
            self._stack[-1].append(self._row)
            self._row = None
        elif tag == "table" and self._stack:
            self.tables.append(self._stack.pop())

    def handle_data(self, data):
        if self._cell is not None and not self._skip:
            self._cell.append(data)


def load_page(path):
    with open(path, encoding="utf-8") as f:
        j = json.load(f)
    return j["parse"]["title"], j["parse"].get("revid"), j["parse"]["text"]["*"]


def league_table(path):
    """Return (title, revid, rows) where rows = [(pos, team, pld, pts), ...]."""
    title, revid, html = load_page(path)
    p = _TableParser()
    p.feed(html)
    for t in p.tables:
        if not t:
            continue
        head = [h.lower() for h in t[0]]
        if {"team", "pld", "pts"} <= set(head) and ("pos" in head or "pos." in head):
            it, ip, ipts = head.index("team"), head.index("pld"), head.index("pts")
            rows = []
            for r in t[1:]:
                # the last "Qualification or relegation" column uses rowspan,
                # so many rows are shorter; Pos..Pts must all be present
                if len(r) <= ipts or not r[0].isdigit():
                    continue
                team = re.sub(r"\s*\((C|R|Q|E|O|A|T|X)\)\s*$", "", r[it]).strip()
                rows.append((r[0], team, int(r[ip]), int(r[ipts].replace("−", "-"))))
            if len(rows) == 20:
                return title, revid, rows
    raise ValueError(f"no 20-team league table found in {path}")


def deduction_notes(path):
    """Footnote/reference text mentioning point deductions, for reporting."""
    _, _, html = load_page(path)
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text)
    hits = re.findall(r"[^.^]{0,160}(?:deduct|docked)[^.]{0,160}\.", text, flags=re.I)
    return sorted(set(h.strip() for h in hits))
