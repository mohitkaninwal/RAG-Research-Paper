from langchain.document_loaders import PyPDFLoader,DirectoryLoader
import os
import pathlib import Path


def load_pdf(file_path:str=None):
    if file_path:
        loader=PyPDFLoader(file_path)
        documents=loader.load()
    else:
        base_dir=Path(__file__).parent.parent.parent
        raw_data_dir=base_dir/'data'/'raw'
        
        loader=DirectoryLoader(raw_data_dir=base_dir/'data'/'raw',loader_cls=PyPDFLoader,glob='*pdf')
        documents=loader.load()
    return documents
