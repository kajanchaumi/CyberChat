
from dotenv import load_dotenv
import os
from src.helper import load_english_pdfs, load_tamil_ocr_pdfs, load_csv_files, clean_document_content, split_docs, download_hugging_face_embeddings, filter_to_minimal_docs
from pinecone import Pinecone
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore


# ------------------ MAIN EXECUTION ------------------

if __name__ == "__main__":
    load_dotenv()

    PINECONE_API_KEY_TA = os.environ.get("PINECONE_API_KEY_TA")
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

    os.environ["PINECONE_API_KEY_TA"] = PINECONE_API_KEY_TA
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

    # Paths to your data folders
    PATH_EN_PDFS = r"D:\CyChat\CyChat2\data\d-en"
    PATH_TA_PDFS = r"D:\CyChat\CyChat2\data\d-ta" # Assuming this is your Tamil PDF path
    PATH_CSV = r"D:\CyChat\CyChat2\data\csv"     # Assuming this is your CSV path
    # 1. Load all data sources
    docs_en = load_english_pdfs(PATH_EN_PDFS)
    docs_ta = load_tamil_ocr_pdfs(PATH_TA_PDFS)
    docs_csv = load_csv_files(PATH_CSV)
    all_docs = docs_en + docs_ta + docs_csv
    if not all_docs:
        print("No documents found. Exiting.")

    filter_data = filter_to_minimal_docs(all_docs)

        # 2. Clean and Split
    cleaned_docs = clean_document_content(filter_data)
    texts_chunk = split_docs(cleaned_docs)


    # Embeddings
    embeddings = download_hugging_face_embeddings()

    # Pinecone setup
    pc = Pinecone(api_key=PINECONE_API_KEY_TA)
    index_name = "cyberchat"

    if not pc.has_index(index_name):
        print("Creating Pinecone index...")
        pc.create_index(
            name=index_name,
            dimension=1024,
            #dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )


print("Uploading documents to Pinecone...")
# Upload in micro-batches to avoid 4MB error
batch_size = 5
for i in range(0, len(texts_chunk), batch_size):
    batch = texts_chunk[i:i+batch_size]
    PineconeVectorStore.from_documents(
        documents=batch,
        index_name=index_name,
        embedding=embeddings,
    )
    print(f"✅ Uploaded batch {i//batch_size + 1} ({len(batch)} docs)")

print("🎉 All documents uploaded successfully!")


