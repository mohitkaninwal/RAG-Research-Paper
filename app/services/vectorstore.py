from langchain_pinecone import PineconeVectorStore
from app.config.settings import settings
from app.core.embedder import Embedder
import pinecone

class VectorStoreService:
    """
    Manages Pinecone vector database.
    
    Why Pinecone?
    - Managed vector database (no setup needed)
    - Fast similarity search
    - Scales automatically
    """
    
    def __init__(self):
        self.embedder = Embedder()
        
        self._initialize_pinecone()
        self.vectorstore = None
    
    def _initialize_pinecone(self):
        """
        Connect to Pinecone using API key.
        This is like logging into Pinecone.
        """
        pinecone.init(
            api_key=settings.PINECONE_API_KEY,
            environment=settings.PINECONE_ENVIRONMENT
        )
    
    def create_index_if_not_exists(self):
        """
        Create Pinecone index if it doesn't exist.
        
        What is an index?
        - Like a table in a database
        - Stores all our document vectors
        - Dimension 384 matches our embedding model
        """
        existing_indexes = pinecone.list_indexes()
        
        if settings.PINECONE_INDEX_NAME not in existing_indexes:
            pinecone.create_index(
                name=settings.PINECONE_INDEX_NAME,
                dimension=384, 
                metric="cosine"  
            )
    
    def from_documents(self, documents):
        """
        Store documents in Pinecone.
        
        Steps:
        1. Create index if needed
        2. Convert documents to vectors
        3. Store in Pinecone
        
        Args:
            documents: List of Document objects (chunked)
        
        Returns:
            PineconeVectorStore object (for later retrieval)
        """
       
        self.create_index_if_not_exists()
        
        self.vectorstore = PineconeVectorStore.from_documents(
            documents=documents,
            embedding=self.embedder.embeddings,
            index_name=settings.PINECONE_INDEX_NAME
        )
        
        return self.vectorstore
    
    def get_retriever(self, top_k=5):
        """
        Get a retriever to search the vector store.
        
        What is a retriever?
        - Tool that finds similar documents to a query
        - Uses cosine similarity (angle between vectors)
        - Returns top_k most similar chunks
        
        Args:
            top_k: Number of similar documents to return (default: 5)
        
        Returns:
            Retriever object
        """
        # If vectorstore not initialized, load existing one
        if self.vectorstore is None:
            self.vectorstore = PineconeVectorStore.from_existing_index(
                index_name=settings.PINECONE_INDEX_NAME,
                embedding=self.embedder.embeddings
            )
        
        
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": top_k} 
        )
        
        return retriever