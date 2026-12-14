from pypdf import PdfReader

reader = PdfReader("sample.pdf")
print("pages:", len(reader.pages))

for i, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    print(i, len(text), repr(text[:80]))