from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

def main():
    print("Loading markdown file...")

    loader = TextLoader("data/autostream_docs.md", encoding="utf-8")
    documents = loader.load()

    print("Splitting text...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    docs = splitter.split_documents(documents)

    print("Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(docs, embeddings)

    print("Saving index...")
    vectorstore.save_local("vectorstore")

    print("Done. Vectorstore created successfully.")

if __name__ == "__main__":
    main()
