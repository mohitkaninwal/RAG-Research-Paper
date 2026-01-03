from app.services.llm import LLMService
from app.core.retriever import Retriever
from typing import Dict

class Generator:
    
    def __init__(self, retriever: Retriever, llm_service: LLMService):
        self.retriever = retriever
        self.llm_service = llm_service
    
    def generate(self, query: str, include_sources: bool = False) -> Dict:
       
        retrieved_docs = self.retriever.retrieve(query)
        
        
        context = self.retriever.format_context(retrieved_docs)
        
       
        answer = self.llm_service.generate_response(query, context)
        
        
        result = {"answer": answer}
        
       
        if include_sources:
            result["sources"] = [
                {
                    "content": doc.page_content[:200] + "...",  
                    "metadata": doc.metadata  
                }
                for doc in retrieved_docs
            ]
        
        return result