from app.services.vectorstore import VectorStoreService
from typing import List
from langchain.schema import Document

class Retriever:
    
    def __init__(self, vectorstore_service: VectorStoreService, top_k: int = 5):
        self.vectorstore_service = vectorstore_service
        self.top_k = top_k
        
        # Get retriever from vector store
        self.retriever = vectorstore_service.get_retriever(top_k=top_k)
    
    def retrieve(self, query: str) -> List[Document]:
       
        docs = self.retriever.get_relevant_documents(query)
        return docs
    
    def format_context(self, documents: List[Document]) -> str:
    
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
           
            context_parts.append(f"[Document {i}]\n{doc.page_content}")
        
        
        return "\n\n---\n\n".join(context_parts)