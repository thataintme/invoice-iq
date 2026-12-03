"""Extractors: each one turns a DocILE document into a DocumentResult."""

import time
from abc import ABC, abstractmethod

from docile.dataset import Document

from schema import DocumentResult, ExtractedField
from ocr_llm import extract_with_llm
from localize import localize

from tqdm import tqdm

class Extractor(ABC):
    """Base class. Subclasses implement _extract(); extract() adds timing and error handling."""

    model = "base"

    def __init__(self, model: str | None = None):
        self.model = model


    @abstractmethod
    def _extract(self, doc: Document) -> DocumentResult:
        """Each extractor writes its own version of this."""

    def extract(self, doc: Document) -> DocumentResult:
        start = time.perf_counter()
        try:
            result = self._extract(doc)
        except Exception as e:  # Debug (one bad document shouldn't stop a 200-doc run)
            result = DocumentResult(docid=doc.docid, extractor=self.name,
                                    model=self.model, error=repr(e))
        result.latency_s = time.perf_counter() - start
        return result

    def extract_all(self, dataset) -> list[DocumentResult]:
        """Run extract() on every document, with a progress bar."""
        return [self.extract(doc) for doc in tqdm(dataset, desc=f"{self.name}")]


class OracleExtractor(Extractor):
    """Cheating extractor for debug and testing the pipeline"""
    """Returns the gold fields. Must score 1.0; anything less means the pipeline is broken."""

    name = "oracle"

    def _extract(self, doc: Document) -> DocumentResult:
        gold_fields = doc.annotation.fields
        extracted_fields = [
            ExtractedField(
                fieldtype=f.fieldtype,
                text=f.text,
                page=f.page,
                bbox=f.bbox.to_tuple(),
                score=1.0,
            )
            for f in gold_fields
        ]
        return DocumentResult(docid=doc.docid, extractor=self.name,
                              model=self.model, fields=extracted_fields)



class OcrLlmExtractor(Extractor):
    """Reads the OCR text with an LLM (Gemini). Returns values without boxes for now."""

    name = "ocr_llm"

    def _extract(self, doc: Document) -> DocumentResult:
        if self.model is None:
            raise ValueError("ocr_llm needs a model name, e.g. get_extractor('ocr_llm', model='...')")
        extracted_fields = extract_with_llm(doc, self.model)
        result = DocumentResult(docid=doc.docid, extractor=self.name, model=self.model,
                        fields=extracted_fields, cost_usd=0.0)
        return localize(result, doc)




# Registry: name -> class. Add "ocr_llm" and "vlm" here later.
EXTRACTORS = {
    OracleExtractor.name: OracleExtractor,
     OcrLlmExtractor.name: OcrLlmExtractor,
}


def get_extractor(name: str, model: str | None = None) -> Extractor:
    if name not in EXTRACTORS:
        raise ValueError(f"Unknown extractor {name!r}. Available: {list_extractors()}")
    return EXTRACTORS[name](model=model)

def list_extractors() -> list[str]:
    return sorted(EXTRACTORS)