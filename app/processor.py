"""PDT to sentence embedding"""
import os
from typing import List
import requests
from llama_index.core import SimpleDirectoryReader
from pypdf import PdfReader

class PDFToSentenceEmbedding():
    """_summary_
    """

    def __init__(self):
        self.api_url = "https://api-inference.huggingface.co/models/BAAI/bge-small-en-v1.5"
        self.hf_token = os.environ['HF_TOKEN']

    def load_document(self, file_path):
        # documents = SimpleDirectoryReader(
        #     input_files=[file_path]
        # ).load_data()

        # return documents
        # with open(file_path, "r", encoding="utf-8") as f:
        #     text = f.read()
        # import re
        # pages = re.split(r"<PAGE\d+>", text)[1:]  # Split by page tags
        # documents = []
        # for i, page in enumerate(pages, 1):
        #     content = re.search(r"<CONTENT_FROM_OCR>(.*?)</CONTENT_FROM_OCR>", page, re.DOTALL)
        #     if content:
        #         doc = {"text": content.group(1).strip(), "metadata": {"page_label": str(i), "file_name": os.path.basename(file_path)}}
        #         documents.append(type('Doc', (), doc))
        # return documents
        try:
            # Read PDF using pypdf
            reader = PdfReader(file_path)
            documents = []
            
            for page_num, page in enumerate(reader.pages, 1):
                text = page.extract_text()
                if text:  # Only add if text was extracted
                    doc = {
                        "text": text.strip(),
                        "metadata": {
                            "page_label": str(page_num),
                            "file_name": os.path.basename(file_path)
                        }
                    }
                    documents.append(type('Doc', (), doc))
            
            return documents
            
        except Exception as e:
            raise ValueError(f"Failed to read PDF file {file_path}: {str(e)}")

    def generate_embedding(self, file_path, userId):
        """Generate embeddings for a document."""
        documents = self.load_document(file_path)
        texts = [doc.text for doc in documents]
        embeddings = self.get_embeddings(texts)

        document_meta_list = [{
            "userId": userId,
            "fileName": doc.metadata['file_name'],  # Ensure file name is captured
            "textIdx": idx,
            "pageLabel": doc.metadata.get('page_label', 'Unknown'),  # Default to 'Unknown' if page_label missing
            "text": doc.text,
            "embedding": embeddings[idx],
            "score": None  # Placeholder for score during retrieval
        } for idx, doc in enumerate(documents)]
        return document_meta_list

    def __call__(self, file_path, userId):
        document_meta_list = self.generate_embedding(file_path, userId)
        return document_meta_list

    def get_embeddings(self,texts:List[str]):

        headers = {"Authorization": f"Bearer {self.hf_token}"}

        def query(payload):
            response = requests.post(self.api_url, headers=headers, json=payload,timeout=360)
            return response.json()
        output = query({
            "inputs": texts,
        })
        return output
