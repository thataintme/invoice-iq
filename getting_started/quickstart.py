from pathlib import Path
from docile.dataset import CachingConfig, Dataset

# Load sample dataset
DATASET_PATH = Path("data/sample-dataset")
sample_dataset = Dataset("dev", DATASET_PATH)

print(f"{sample_dataset} with {len(sample_dataset)} docs and {sample_dataset.total_page_count()} pages")

sample_doc = sample_dataset[0]
print(sample_doc)

# ---


# Browse available document resources

pdf_bytes = sample_doc.data_paths.pdf_path(sample_doc.docid).read_bytes()
print(pdf_bytes[:20])

sample_doc.page_image(page=0, image_size=(500, None))

# ---


# Access & visualize annotations, Show in dataset browser

print(f"{sample_doc.annotation.fields[0]=}\n")
print(f"{sample_doc.annotation.li_fields[0]=}\n")
print(f"{sample_doc.annotation.li_headers[0]=}\n")
print(f"{sample_doc.annotation.cluster_id=}")
print(f"{sample_doc.annotation.document_type=}")
print(f"{len(sample_doc.annotation.get_table_grid(page=0).rows_bbox_with_type)=}")
print()
print("Access raw annotations dictionary:")
print(f"{sample_doc.annotation.content.keys()=}")



from docile.tools.dataset_browser import DatasetBrowser
browser = DatasetBrowser(sample_dataset)
print()
# ---


# Access pre-computed OCR
#     comes in 2 forms - regular and snapped
words = sample_doc.ocr.get_all_words(page=0)
snapped_words = sample_doc.ocr.get_all_words(page=0, snapped=True)
print(words[0])
print(snapped_words[0])

# ---


# TODO: Delete this file