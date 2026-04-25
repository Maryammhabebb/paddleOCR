import html
import re
from typing import Dict, List, Optional, Tuple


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


def to_xyxy_bbox(box) -> Optional[Tuple[float, float, float, float]]:
    """Convert different bbox formats to (x_min, y_min, x_max, y_max)."""
    if box is None:
        return None

    if hasattr(box, "tolist"):
        box = box.tolist()

    if not isinstance(box, (list, tuple)):
        return None

    if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
        x1, y1, x2, y2 = [float(v) for v in box]
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)

    if len(box) >= 8:
        pts = list(box)[:8]
        xs = [float(pts[i]) for i in range(0, len(pts), 2)]
        ys = [float(pts[i]) for i in range(1, len(pts), 2)]
        return min(xs), min(ys), max(xs), max(ys)

    return None


def bbox_contains_point(bbox: Optional[Tuple[float, float, float, float]], x: float, y: float) -> bool:
    if bbox is None:
        return False
    x_min, y_min, x_max, y_max = bbox
    return x_min <= x <= x_max and y_min <= y <= y_max


def bbox_center(bbox: Optional[Tuple[float, float, float, float]]) -> Optional[Tuple[float, float]]:
    if bbox is None:
        return None
    x_min, y_min, x_max, y_max = bbox
    return ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)


def format_result_as_text(result: Dict) -> str:
    """Render one pipeline result into readable line-based text."""
    lines: List[str] = []
    doc = result.get("document", {})
    stats = result.get("statistics", {})
    ocr = result.get("ocr", {})

    lines.append(f"Document: {doc.get('name', '')} ({doc.get('path', '')})")
    lines.append(f"Processed Seconds: {doc.get('processed_time_seconds', 0)}")
    lines.append(f"OCR Avg Confidence: {stats.get('ocr_average_confidence', 0):.3f}")
    lines.append(f"Tables Detected: {stats.get('tables_detected', 0)}")
    lines.append(f"Tables Avg Confidence: {stats.get('tables_average_confidence', 0):.3f}")
    lines.append("")

    lines.append("OCR Lines:")
    for item in ocr.get("lines", []):
        txt = str(item.get("text", "")).replace("\n", " ").strip()
        lines.append(
            f"[{item.get('index', -1):04d}] ({item.get('lang', '?')}) conf={item.get('confidence', 0):.3f} | {txt}"
        )

    lines.append("")
    lines.append("Tables:")
    for table in result.get("tables", []):
        table_id = table.get("table_id", "table")
        shape = table.get("table_data", {}).get("shape", [0, 0])
        lines.append(f"{table_id} shape={shape}")

        for cell in table.get("cells", []):
            txt = str(cell.get("text", "")).replace("\n", " ").strip()
            lines.append(
                f"  r={cell.get('row', -1)} c={cell.get('col', -1)} conf={cell.get('confidence', 0):.3f} | {txt}"
            )

    return "\n".join(lines)
