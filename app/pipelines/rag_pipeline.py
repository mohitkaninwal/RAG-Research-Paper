from app.services.vectorstore import VectorStoreService
from app.services.llm import LLMService
from app.core.retriever import Retriever
from app.core.generator import Generator
from typing import Dict

class RAGPipeline:
    
    def __init__(self, top_k: int = 5):
        self.vectorstore_service = VectorStoreService()
        self.llm_service = LLMService()
        self.retriever = Retriever(self.vectorstore_service, top_k=top_k)
        self.generator = Generator(self.retriever, self.llm_service)
    
    def query(self, question: str, include_sources: bool = True) -> Dict:
       
        return self.generator.generate(question, include_sources=include_sources)