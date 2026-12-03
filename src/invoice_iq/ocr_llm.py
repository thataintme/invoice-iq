"""OCR + LLM extraction with Gemini: prompt, API call (with retries and a disk cache), parsing."""

import hashlib
import json
import os
import time
from pathlib import Path

from docile.dataset import KILE_FIELDTYPES, Document
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from ocr import ocr_text
from schema import ExtractedField


load_dotenv()

CACHE_DIR = Path("outputs/cache/ocr_llm")  # relative to the repo root: run scripts from there
PROMPT_VERSION = "v2"  # bump when you change the prompt, so runs stay distinguishable

# One line per KILE field type. The model only knows what a field means from this text.
FIELD_DESCRIPTIONS = {
    "document_id": "the document's own number, e.g. the invoice number",
    "date_issue": "date the document was issued",
    "date_due": "date payment is due",
    "order_id": "an order or purchase-order number that isn't clearly the customer's or vendor's",
    "customer_order_id": "the customer's own order / PO number",
    "vendor_order_id": "the vendor's own order or sales-order number",
    "payment_terms": "payment terms text, e.g. 'Net 30', 'due immediately'",
    "payment_reference": "reference to quote when paying (may equal the document number)",
    "amount_total_net": "total before tax",
    "amount_total_tax": "total tax amount",
    "amount_total_gross": "total including tax",
    "amount_due": "amount still to be paid",
    "amount_paid": "amount already paid",
    "currency_code_amount_due": "currency of the amount due, as printed (e.g. 'USD', '$', 'EUR')",
    "tax_detail_rate": "a tax rate in a tax breakdown row (e.g. '20%')",
    "tax_detail_net": "net amount in a tax breakdown row",
    "tax_detail_tax": "tax amount in a tax breakdown row",
    "tax_detail_gross": "gross amount in a tax breakdown row",
    "vendor_name": "name of the seller / issuer",
    "vendor_address": "full address of the seller",
    "vendor_email": "seller's email address",
    "vendor_tax_id": "seller's tax / VAT id",
    "vendor_registration_id": "seller's company registration number",
    "customer_billing_name": "name of the customer being billed",
    "customer_billing_address": "billing address of the customer",
    "customer_delivery_name": "name of the ship-to / delivery recipient",
    "customer_delivery_address": "ship-to / delivery address",
    "customer_other_name": "another customer-side name that isn't billing or delivery",
    "customer_other_address": "another customer-side address that isn't billing or delivery",
    "customer_id": "the customer's account or customer number",
    "customer_tax_id": "customer's tax / VAT id",
    "customer_registration_id": "customer's company registration number",
    "iban": "IBAN bank account number",
    "bic": "BIC / SWIFT code",
    "bank_num": "bank number / routing / sort code",
    "account_num": "bank account number (not IBAN)",
}
assert set(FIELD_DESCRIPTIONS) == set(KILE_FIELDTYPES), "descriptions must cover all 36 field types"

PROMPT_TEMPLATE = """You extract key information from a business document (usually an invoice).
Below is the document's OCR text, in reading order. Pages are marked with '--- page N ---' (N starts at 0).

Field types you may use (and nothing else):
{field_list}

Rules:
1. Copy each value's text EXACTLY as it appears in the OCR text: same spelling, spacing, punctuation and number format.
2. If a field is not present, leave it out. Never guess or compute a value.
3. A field type can occur several times (e.g. an address printed twice): list each occurrence.
4. The same text can belong to two field types (e.g. document_id and payment_reference): list it once for each.
5. "page" is the page number from the markers; use 0 if there are no markers.
6. Never correct spelling or OCR mistakes: copy the text even if it looks wrong.
7. Names: copy in full, including suffixes like "LLC", "Inc.", "U.S.A.".
8. Addresses: when a name is printed directly above the street as one block, include the name lines in the address.
9. currency_code_amount_due may be just a symbol printed next to the amount (e.g. "$"). Extract it as printed.
10. If one printed amount is both the total and the amount due, list it under both amount_total_gross and amount_due.

Return JSON: {{"fields": [{{"fieldtype": ..., "text": ..., "page": ...}}, ...]}}

OCR text:
<<<
{ocr}
>>>"""

# JSON schema Gemini must follow. The enum stops it from inventing field types.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "fields": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fieldtype": {"type": "string", "enum": list(KILE_FIELDTYPES)},
                    "text": {"type": "string"},
                    "page": {"type": "integer"},
                },
                "required": ["fieldtype", "text", "page"],
            },
        }
    },
    "required": ["fields"],
}


def build_prompt(doc: Document) -> str:
    field_list = "\n".join(f"- {ft}: {desc}" for ft, desc in FIELD_DESCRIPTIONS.items())
    return PROMPT_TEMPLATE.format(field_list=field_list, ocr=ocr_text(doc))


_last_call_time = 0.0  # when we last sent a request (shared by all calls in this process)


def _wait_for_rate_limit(rate_per_minute: int) -> None:
    """Sleep just long enough to stay under rate_per_minute requests."""
    global _last_call_time
    min_interval = 60.0 / rate_per_minute           # 15/min -> one request every 4 s
    elapsed = time.monotonic() - _last_call_time
    if elapsed < min_interval:
        time.sleep(min_interval - elapsed)
    _last_call_time = time.monotonic()


def call_gemini(prompt: str, model: str, rate_per_minute: int = 15, max_retries: int = 5) -> str:
    """Send one prompt and return the raw JSON text.

    Spaces requests to stay under rate_per_minute, and retries on rate-limit (429) and
    Google-side (5xx) errors with growing waits.
    """
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=RESPONSE_SCHEMA,
        temperature=0.0,  # as deterministic as possible, so runs are comparable
    )
    for attempt in range(max_retries):
        _wait_for_rate_limit(rate_per_minute)
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
            return response.text
        except errors.APIError as e:
            retryable = e.code == 429 or e.code >= 500  # rate limit or Google-side error
            if not retryable or attempt == max_retries - 1:
                raise
            wait = 60.0 / rate_per_minute * 2 ** (attempt + 1)  # 15/min: 8s, 16s, 32s, ...
            print(f"Gemini error {e.code}, retrying in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")

def cached_call(prompt: str, model: str) -> str:
    """Return the cached response for this exact (model, prompt) if we have it, else call and cache.

    The key is a hash of model + prompt, so changing the prompt or the OCR text automatically
    means a fresh call, and re-running anything else costs zero calls.
    """
    key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:16]
    path = CACHE_DIR / model.replace("/", "_") / f"{key}.json"
    if path.exists():
        return path.read_text(encoding="utf-8")
    text = call_gemini(prompt, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def parse_response(raw: str) -> list[ExtractedField]:
    """Turn Gemini's JSON into extracted_fields (no boxes yet: localization comes later)."""
    data = json.loads(raw)
    extracted_fields = []
    for item in data.get("fields", []):
        text = str(item.get("text", "")).strip()
        if item.get("fieldtype") not in FIELD_DESCRIPTIONS or not text:
            continue  # skip unknown field types and empty values
        extracted_fields.append(
            ExtractedField(fieldtype=item["fieldtype"], text=text, page=item.get("page", 0))
        )
    return extracted_fields


def extract_with_llm(doc: Document, model: str) -> list[ExtractedField]:
    return parse_response(cached_call(build_prompt(doc), model))
