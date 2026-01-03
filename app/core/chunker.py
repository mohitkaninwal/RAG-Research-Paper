from app.config.settings import settings
from langchain.text_splitter import RecursiveCharacterTextSplitter

def text_split(extracted_data):
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=settings.CHUNK_SIZE,chunk_overlap=setings.CHUNK_OVERLAP)
    text_chunks=text_splitter.split_documents(extracted_data)
    
    return text_chunks