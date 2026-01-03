from app.core.loader import load_pdf
from app.core.chunker import text_split
from app.services.vectorstore import VectorStoreService
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IngestionPipeline:
    
    def __init__(self):
        self.vectorstore_service = VectorStoreService()
    
    def ingest(self, file_path: str = None) -> dict:
      
        try:
           
            logger.info("Loading documents...")
            documents = load_pdf(file_path)
            logger.info(f"Loaded {len(documents)} documents")
            
            if not documents:
                raise ValueError("No documents found")
            
            logger.info("Chunking documents...")
            chunks = text_split(documents)
            logger.info(f"Created {len(chunks)} chunks")
            
            logger.info("Storing in vector database...")
            self.vectorstore_service.from_documents(chunks)
            logger.info("Successfully stored in vector database")
            
            return {
                "status": "success",
                "documents_loaded": len(documents),
                "chunks_created": len(chunks)
            }
        
        except Exception as e:
            logger.error(f"Ingestion failed: {str(e)}")
            raise