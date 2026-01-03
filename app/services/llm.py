from langchain_groq import ChatGroq
from app.config.settings import settings

class LLMService:
   
    def __init__(self):
        # Initialize Groq LLM
        self.llm = ChatGroq(
            groq_api_key=settings.GROQ_API_KEY,
            model_name=settings.GROQ_MODEL_NAME,
            temperature=0.1  
        )
    
    def generate_response(self, question: str, context: str) -> str:
       
        
        prompt = f"""You are a helpful assistant. Answer the question using ONLY the provided context. If not found in the context, say "Context not found", dont provide any other information or try to make up an answer.
        
        Context:
        {context}
        
        Question: {question}
        
        Answer:"""
        
        # Get response from LLM
        response = self.llm.invoke(prompt)
        
        # Extract text content from response
        return response.content