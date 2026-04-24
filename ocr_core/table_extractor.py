from typing import Any, Dict, List

from paddleocr import PPStructureV3

from .config import PipelineConfig
from .helpers import parse_html_rows, safe_mean


class PPStructureTableExtractor:
    """Extract table structure and table OCR details using PPStructureV3."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = PPStructureV3()

    def extract(self, image) -> Dict[str, Any]:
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
                parsed = self._parse_table(table, table_idx)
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

    def _parse_table(self, table: Any, table_idx: int) -> Dict[str, Any]:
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

        table_ocr_pred = table.get("table_ocr_pred", {}) if hasattr(table, "get") else {}
        rec_texts = table_ocr_pred.get("rec_texts", []) if isinstance(table_ocr_pred, dict) else []
        rec_scores = table_ocr_pred.get("rec_scores", []) if isinstance(table_ocr_pred, dict) else []
        rec_boxes = table_ocr_pred.get("rec_boxes", []) if isinstance(table_ocr_pred, dict) else []

        cells = []
        flat_idx = 0
        for r_idx, row in enumerate(rows):
            for c_idx, text in enumerate(row):
                conf = float(rec_scores[flat_idx]) if flat_idx < len(rec_scores) else 0.0
                src_text = str(rec_texts[flat_idx]) if flat_idx < len(rec_texts) else str(text)
                box = rec_boxes[flat_idx] if flat_idx < len(rec_boxes) else None
                if hasattr(box, "tolist"):
                    box = box.tolist()
                cells.append(
                    {
                        "row": r_idx,
                        "col": c_idx,
                        "text": src_text if src_text else str(text),
                        "confidence": conf,
                        "bbox": box,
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
