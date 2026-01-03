from langchain.embeddings import HuggingFaceEmbeddings
from app.config.settings import settings

class Embedder:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Embedder, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not hasattr(self, 'initialized'):
            self.embeddings = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL_NAME
            )
            self.initialized = True
    
    def embed_documents(self, texts):
        """Embed multiple documents (for vector store indexing)"""
        if isinstance(texts, list) and len(texts) > 0:
            if hasattr(texts[0], 'page_content'):
                # Handle Document objects
                texts = [doc.page_content for doc in texts]
        return self.embeddings.embed_documents(texts)
    
    def embed_query(self, text: str):
        """Embed a single query (for similarity search)"""
        return self.embeddings.embed_query(text)