from docile.dataset import Dataset, BBox, Field
from extractors import get_extractor
import docile.evaluation

def to_docile_fields(result):
    """Convert the DocumentResult output of an extractor into DocILE's own "Field" objects (docile.dataset.Field)"""
    docile_fields = []

    for i in result.fields:
        if i.bbox is None or i.page is None:    # Evaluator cannot score a Field if bbox or page is None so skip them
            continue
        f = Field(bbox=BBox(*i.bbox), page=i.page, fieldtype=i.fieldtype, text=i.text, score=i.score)
        docile_fields.append(f)
    return docile_fields
        

def evaluate(dataset, results):
    kile_predictions = {} # KILE is one of two tasks on the DocILE dataset. The other is LIR which is out of scope for this project
    for result in results:    
        dfields = to_docile_fields(result)
        kile_predictions[result.docid] = dfields
        
    eval_result = docile.evaluation.evaluate_dataset(dataset, docid_to_kile_predictions=kile_predictions, docid_to_lir_predictions={})
    return eval_result




# # Debug
# # Run the extractor over a sample
# ds = Dataset("dev", "data/sample-dataset")
# result = get_extractor("oracle").extract(ds[0])
# dfields_list = to_docile_fields(result)
# print(f"Total extracted fields: {len(result.fields)} \t Total after conversion: {len(dfields_list)}")
# print(f"Missed: {len(result.fields) - len(dfields_list)} fields")

# eval_result = evaluate(ds, [result])
# print(f"Evaluation done (KILE)")
# print(eval_result.get_metrics("kile"))