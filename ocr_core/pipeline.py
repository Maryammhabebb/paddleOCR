import time
from pathlib import Path
from typing import Any, Dict

from .config import PipelineConfig
from .helpers import safe_mean
from .ocr_engine import PaddleTextEngine
from .table_extractor import PPStructureTableExtractor


class OCRPipeline:
    """Unified pipeline: full OCR + table extraction + confidence stats."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.text_engine = PaddleTextEngine(self.config)
        self.table_extractor = PPStructureTableExtractor(self.config)

    def process_image(self, image_path: str) -> Dict[str, Any]:
        start = time.time()
        image = self.text_engine.read_image(image_path)

        text_output = self.text_engine.extract(image)
        table_output = self.table_extractor.extract(image, text_output.get("lines", []))

        elapsed = round(time.time() - start, 2)
        table_conf = [t["metadata"]["average_confidence"] for t in table_output["tables"]]

        return {
            "status": "success",
            "document": {
                "path": image_path,
                "name": Path(image_path).name,
                "processed_time_seconds": elapsed,
            },
            "ocr": text_output,
            "tables": table_output["tables"],
            "statistics": {
                "tables_detected": len(table_output["tables"]),
                "ocr_average_confidence": text_output["statistics"]["average_confidence"],
                "tables_average_confidence": safe_mean(table_conf),
                "overall_average_confidence": safe_mean(
                    [text_output["statistics"]["average_confidence"]] + table_conf
                ),
            },
        }
