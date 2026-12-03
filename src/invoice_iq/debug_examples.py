"""Code examples to debug an extractor"""


"""Run the oracle extractor over a sample"""
# from docile.dataset import Dataset, BBox, Field
# from extractors import get_extractor
# ds = Dataset("dev", "data/sample-dataset")
# result = get_extractor("oracle").extract(ds[0])
# dfields_list = to_docile_fields(result)
# print(f"Total extracted fields: {len(result.fields)} \t Total after conversion: {len(dfields_list)}")
# print(f"Missed: {len(result.fields) - len(dfields_list)} fields")

# eval_result = evaluate(ds, [result])
# print(f"Evaluation done (KILE)")
# print(eval_result.get_metrics("kile"))


"""Run the OCR+LLM extractor over a sample"""
# from docile.dataset import Dataset
# from extractors import get_extractor
# from text_metrics import text_metrics
# import json

# ids = json.load(open("data/splits/train_20.json"))
# ds = Dataset("train_20", "data/docile", docids=ids)

# extractor = get_extractor("ocr_llm", model="gemini-3.5-flash-lite")   # create once, reuse

# results = get_extractor("ocr_llm", model="gemini-3.5-flash-lite").extract_all(ds)     # one DocumentResult per document

# print(text_metrics(ds, results))
# for r in results:
#     if r.error:
#         print(r.docid, r.error)                       # any doc that failed



"""View mistakes done by an extractor"""
# from docile.dataset import Dataset
# from extractors import get_extractor
# from text_metrics import text_metrics
# import json

# ids = json.load(open("data/splits/train_20.json"))
# ds = Dataset("train_20", "data/docile", docids=ids)

# extractor = get_extractor("ocr_llm", model="gemini-3.5-flash-lite")   # create once, reuse

# results = get_extractor("ocr_llm", model="gemini-3.5-flash-lite").extract_all(ds)     # one DocumentResult per document

# print(text_metrics(ds, results))
# for r in results:
#     if r.error:
#         print(r.docid, r.error)                       # any doc that failed

# from show_errors import show_errors

# show_errors(ds, results)