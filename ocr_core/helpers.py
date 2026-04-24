import html
import re
from typing import List


def parse_html_rows(pred_html: str) -> List[List[str]]:
    """Parse table rows from PPStructure HTML output."""
    if not pred_html:
        return []

    rows = []
    tr_blocks = re.findall(r"<tr[^>]*>(.*?)</tr>", pred_html, flags=re.IGNORECASE | re.DOTALL)
    for tr in tr_blocks:
        cell_blocks = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.IGNORECASE | re.DOTALL)
        row = []
        for raw in cell_blocks:
            text = re.sub(r"<[^>]+>", " ", raw)
            text = html.unescape(text)
            text = re.sub(r"\s+", " ", text).strip()
            row.append(text)
        if row:
            rows.append(row)

    if rows:
        max_cols = max(len(r) for r in rows)
        rows = [r + [""] * (max_cols - len(r)) for r in rows]

    return rows


def safe_mean(values):
    if not values:
        return 0.0
    return float(sum(values) / len(values))
