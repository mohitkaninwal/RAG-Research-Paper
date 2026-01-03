from pydantic_settings import BaseSettings
import os

class Settings(BaseSettings):
    PINECONE_API_KEY: str
    PINECONE_ENVIRONMENT: str
    PINECONE_INDEX_NAME: str
    
    GROQ_API_KEY: str
    GROQ_MODEL_NAME: str="llama-3.1-70b-versatile"
    EMBEDDING_MODEL_NAME: str="sentence-transformers/all-MiniLM-L6-v2"
    CHUNK_SIZE: int=500
    CHUNK_OVERLAP: int=50

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()