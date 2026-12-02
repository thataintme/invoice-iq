from dataclasses import dataclass, field, asdict

@dataclass
class ExtractedField:            # one value found in the document
    fieldtype: str
    text: str
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    score: float | None = None

@dataclass
class DocumentResult:            # everything for one document
    docid: str
    extractor: str
    model: str | None = None
    fields: list[ExtractedField] = field(default_factory=list)   # ← the list of above calues
    latency_s: float | None = None
    cost_usd: float | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DocumentResult":
        d = dict(d)                      # copy, so we don't change the caller's dict
        extracted_fields = []
        for f in d.pop("fields", []):    # take the "fields" out of d. This is the part with confusing use of the word "field". The word "field" here is mean to represent actually an "ATTRIBUTE" in the dataset(according to python's dict), and "field"is meant to be the actual dataset field which is this entire dict itself
            f = dict(f)
            if f.get("bbox") is not None:
                f["bbox"] = tuple(f["bbox"])   # Handling the case of coordinate values. JSON turns the tuple into a list normally
            extracted_fields.append(ExtractedField(**f))
        return cls(**d, fields=extracted_fields)