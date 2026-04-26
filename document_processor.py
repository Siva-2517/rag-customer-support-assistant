"""
Document Processing Module
============================
Handles the complete pipeline from raw PDF files to searchable
vector embeddings stored in ChromaDB.

Pipeline stages:
  1. Load PDF → extract raw text from each page
  2. Split text into overlapping chunks for granular retrieval
  3. Generate vector embeddings for each chunk
  4. Store embeddings in ChromaDB with metadata

Design decisions:
  - RecursiveCharacterTextSplitter is used because it respects natural
    text boundaries (paragraphs, sentences) unlike simple character splitting
  - Chunk overlap prevents information loss at chunk boundaries
  - Page number metadata enables source attribution in responses
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import config


class DocumentProcessor:
    """
    Orchestrates the full document ingestion pipeline.
    Takes a PDF file path and produces a searchable ChromaDB collection.
    """

    def __init__(self):
        # Set up the text splitter with our configured parameters
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            # Split priorities: double newline > single newline > sentence > word > char
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        # Initialize the embedding model (downloads on first run, ~80MB)
        # This runs locally — no API calls or costs
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def load_pdf(self, file_path: str) -> list:
        """
        Reads a PDF file and returns a list of Document objects,
        one per page. Each document includes page content and metadata
        like page number.

        Args:
            file_path: Path to the PDF file on disk.

        Returns:
            List of LangChain Document objects with text and metadata.
        """
        loader = PyPDFLoader(file_path)
        pages = loader.load()
        print(f"Loaded {len(pages)} pages from: {file_path}")
        return pages

    def chunk_documents(self, documents: list) -> list:
        """
        Splits loaded documents into smaller, overlapping text chunks.
        Each chunk retains the metadata from its source document
        (page number, source file) for traceability.

        Args:
            documents: List of Document objects from the PDF loader.

        Returns:
            List of smaller Document chunks ready for embedding.
        """
        chunks = self.text_splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks "
              f"(chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
        return chunks

    def create_vector_store(self, chunks: list) -> Chroma:
        """
        Generates embeddings for each chunk and stores them in ChromaDB.
        The vector store is persisted to disk so it survives restarts.

        Args:
            chunks: List of Document chunks to embed and store.

        Returns:
            Chroma vector store instance ready for similarity searches.
        """
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_model,
            collection_name=config.CHROMA_COLLECTION_NAME,
            persist_directory=config.CHROMA_PERSIST_DIR,
        )
        print(f"Stored {len(chunks)} embeddings in ChromaDB "
              f"(collection: {config.CHROMA_COLLECTION_NAME})")
        return vector_store

    def load_existing_store(self) -> Chroma:
        """
        Loads a previously created ChromaDB collection from disk.
        Useful when the app restarts and we don't want to re-process
        the PDF every time.

        Returns:
            Chroma vector store instance loaded from persistent storage.
        """
        vector_store = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=self.embedding_model,
            persist_directory=config.CHROMA_PERSIST_DIR,
        )
        count = vector_store._collection.count()
        print(f"Loaded existing ChromaDB store with {count} documents")
        return vector_store

    def process_pdf(self, file_path: str) -> Chroma:
        """
        End-to-end pipeline: PDF → chunks → embeddings → ChromaDB.
        This is the main method to call for ingesting a new document.

        Args:
            file_path: Path to the PDF file to process.

        Returns:
            Chroma vector store with the document's content indexed.
        """
        pages = self.load_pdf(file_path)
        chunks = self.chunk_documents(pages)
        vector_store = self.create_vector_store(chunks)
        return vector_store


# Quick test when running this module directly
if __name__ == "__main__":
    processor = DocumentProcessor()
    store = processor.process_pdf("knowledge_base/customer_support_kb.pdf")
    print("Document processing complete!")
