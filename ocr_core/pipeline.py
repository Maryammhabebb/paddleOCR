import time
from pathlib import Path
from typing import Any, Dict

from .config import PipelineConfig
from .helpers import safe_mean
from .ocr_engine import PaddleTextEngine
from .table_extractor import PPStructureTableExtractor
from .text_processor import TextProcessor
from .image_preprocessor import ImagePreprocessor


class OCRPipeline:
    """Unified pipeline: full OCR + table extraction + confidence stats."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.text_engine = PaddleTextEngine(self.config)
        self.table_extractor = PPStructureTableExtractor(self.config)
        self.text_processor = TextProcessor(
            normalize_numerals_enabled=True,
            dedup_enabled=True,
            overlap_threshold=0.6,
            # Bilingual: prefer Arabic, then English
            lang_priority=["ar", "en"],
        )
        self.image_preprocessor = ImagePreprocessor(
            enable_deskew=False,  # DISABLED: check if causing issues
            enable_contrast=False,  # DISABLED: check if causing issues
            enable_denoise=False,  # DISABLED: check if causing issues
            enable_signature_mask=False,  # DISABLED: was breaking table detection
            enable_crop_to_table=False,
            signature_mask_aggressiveness=0.5,
        )

    def process_image(self, image_path: str) -> Dict[str, Any]:
        start = time.time()
        image = self.text_engine.read_image(image_path)
        
        # Preprocess image: deskew, denoise, enhance contrast, mask signatures
        image = self.image_preprocessor.process(image)

        text_output = self.text_engine.extract(image)
        
        # Process text: normalize numerals, deduplicate overlapping lines
        lines = text_output.get("lines", [])
        lines = self.text_processor.process(lines)
        text_output["lines"] = lines
        
        table_output = self.table_extractor.extract(image, lines)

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
