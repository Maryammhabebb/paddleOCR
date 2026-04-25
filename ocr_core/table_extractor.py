from typing import Any, Dict, List

from paddleocr import PPStructureV3

from .config import PipelineConfig
from .helpers import bbox_center, bbox_contains_point, parse_html_rows, safe_mean, to_xyxy_bbox


class PPStructureTableExtractor:
    """Extract table structure and table OCR details using PPStructureV3."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = PPStructureV3()

    def extract(self, image, ocr_lines: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
        pages = self.model.predict(
            image,
            use_doc_unwarping=self.config.use_doc_unwarping,
            use_doc_orientation_classify=self.config.use_doc_orientation_classify,
        )

        tables: List[Dict[str, Any]] = []
        table_idx = 0

        for page in pages:
            table_list = page.get("table_res_list", []) if hasattr(page, "get") else []
            for table in table_list:
                parsed = self._parse_table(table, table_idx, ocr_lines or [])
                if parsed:
                    tables.append(parsed)
                    table_idx += 1

        table_conf = [t["metadata"]["average_confidence"] for t in tables]
        return {
            "tables": tables,
            "statistics": {
                "table_count": len(tables),
                "average_table_confidence": safe_mean(table_conf),
            },
        }

    def _parse_table(self, table: Any, table_idx: int, ocr_lines: List[Dict[str, Any]]) -> Dict[str, Any]:
        pred_html = table.get("pred_html", "") if hasattr(table, "get") else ""
        rows = parse_html_rows(pred_html)
        if not rows:
            return {}

        num_rows = len(rows)
        num_cols = max(len(r) for r in rows) if rows else 0
        if num_rows * num_cols < self.config.table_min_cells:
            return {}

        headers = rows[0]
        body_rows = rows[1:] if len(rows) > 1 else []

        cell_boxes_raw = table.get("cell_box_list", []) if hasattr(table, "get") else []
        cell_boxes = [to_xyxy_bbox(b) for b in cell_boxes_raw]

        cells = []
        flat_idx = 0
        for r_idx, row in enumerate(rows):
            for c_idx, text in enumerate(row):
                cell_bbox = cell_boxes[flat_idx] if flat_idx < len(cell_boxes) else None

                matched = []
                for line in ocr_lines:
                    line_bbox = to_xyxy_bbox(line.get("bbox"))
                    center = bbox_center(line_bbox)
                    if center and bbox_contains_point(cell_bbox, center[0], center[1]):
                        matched.append(line)

                # Preserve structural reading order inside a cell, not confidence ranking.
                matched = sorted(matched, key=lambda x: x.get("index", 999999))
                merged_text = " ".join([str(m.get("text", "")).strip() for m in matched if str(m.get("text", "")).strip()])
                merged_conf = safe_mean([float(m.get("confidence", 0)) for m in matched]) if matched else 0.0

                final_text = merged_text if merged_text else str(text)

                cells.append(
                    {
                        "row": r_idx,
                        "col": c_idx,
                        "text": final_text,
                        "confidence": merged_conf,
                        "bbox": list(cell_bbox) if cell_bbox else None,
                        "ocr_matches": [m.get("index") for m in matched],
                    }
                )
                flat_idx += 1

        confidences = [c["confidence"] for c in cells if c["confidence"] > 0]

        return {
            "table_id": f"table_{table_idx}",
            "table_data": {
                "headers": headers,
                "rows": body_rows,
                "shape": [num_rows, num_cols],
            },
            "cells": cells,
            "metadata": {
                "cell_count": len(cells),
                "average_confidence": safe_mean(confidences),
                "min_confidence": min(confidences) if confidences else 0.0,
                "max_confidence": max(confidences) if confidences else 0.0,
            },
        }
