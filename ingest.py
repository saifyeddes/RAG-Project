from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DOCUMENTS_PATH = "documents"
CHROMA_PATH = "chroma_db"


def main():
    print("Chargement des documents...")

    loader = PyPDFDirectoryLoader(DOCUMENTS_PATH)
    documents = loader.load()

    print(f"Nombre de pages chargées : {len(documents)}")

    if len(documents) == 0:
        print("Aucun document trouvé. Mettez vos PDF dans le dossier documents.")
        return

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Nombre de chunks créés : {len(chunks)}")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )

    print("Base vectorielle ChromaDB créée avec succès.")


if __name__ == "__main__":
    main()