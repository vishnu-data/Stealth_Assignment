import os
import tempfile
from typing import List, Any, Optional
import warnings
warnings.filterwarnings("ignore")

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredPowerPointLoader,
    UnstructuredExcelLoader
)

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Main Class function for the QA-LLM-Retrieval-Chain
class MultiRagSystem:
    def __init__(self):
        self.vectorstores = None
        self.retriever = None
        self.llm = None
        self.embeddings = None
        self.qa_chain = None
        self.chunks = []
        self.setup_embeddings()
    
    def setup_embeddings(self):
        print("Trying to Initialize the Embedding model")
        try:
            model_name = 'sentence-transformers/all-MiniLM-L6-v2'
            self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
            print("The Embedding model has been successfully created!!")
        except Exception as e:
            print(f"There was an error occurred while creating the embedding model: {e}")
            return f"There was an error occurred while creating the embedding model: {e}"
    
    def create_llm(self, model_name):
        print("Trying to create Your model")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(model_name)
            
            # Add pad_token if it doesn't exist
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            pipe = pipeline(
                'text-generation',
                tokenizer=tokenizer,
                model=model,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id
            )
            self.llm = HuggingFacePipeline(pipeline=pipe)
            return f"Your model {model_name} has been created successfully"
        except Exception as e1:
            return f"There was an error in creating the model: {e1}"
    
    def process_files(self, files):
        if not files:
            return "Please try uploading a file"
        
        documents = []
        temp_files = []
        
        try:
            for file in files:
                # Save uploaded file to temporary location
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=f"_{file.filename}")
                file.save(temp_file.name)
                temp_files.append(temp_file.name)
                
                filename = file.filename.lower()
                loader_docs = []
                
                if filename.endswith('.txt'):
                    loader = TextLoader(temp_file.name)
                    loader_docs = loader.load()
                elif filename.endswith('.pdf'):
                    loader = PyPDFLoader(temp_file.name)
                    loader_docs = loader.load()
                elif filename.endswith('.csv'):
                    loader = CSVLoader(temp_file.name)
                    loader_docs = loader.load()
                elif filename.endswith(('.ppt', '.pptx')):
                    loader = UnstructuredPowerPointLoader(temp_file.name)
                    loader_docs = loader.load()
                elif filename.endswith(('.xls', '.xlsx')):
                    loader = UnstructuredExcelLoader(temp_file.name)
                    loader_docs = loader.load()
                elif filename.endswith(('.doc', '.docx')):
                    loader = UnstructuredWordDocumentLoader(temp_file.name)
                    loader_docs = loader.load()
                else:
                    continue

                documents.extend(loader_docs)
                print(f"Loaded {len(loader_docs)} documents from {filename}")
                
        except Exception as e2:
            # Clean up temp files
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except:
                    pass
            return f"Error Loading the File: {e2}"
        
        try:
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            new_chunks = text_splitter.split_documents(documents)
            self.chunks.extend(new_chunks)
            
            # Clean up temp files
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except:
                    pass
                    
            return f"Your document is loaded successfully and {len(new_chunks)} chunks were split"
        except Exception as e3:
            # Clean up temp files
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except:
                    pass
            return f"There is an error in splitting the documents: {e3}"
    
    def create_vdb(self):
        if not self.chunks:
            return "Your documents are not preprocessed"
        if not self.embeddings:
            return "Your embeddings are not initialized"
        try:
            vector_db = FAISS.from_documents(self.chunks, self.embeddings)
            self.retriever = vector_db.as_retriever()
            return "Successfully the Vector Database has been created"
        except Exception as e4:
            return f"There is an error in creating the Vector Database: {e4}"
    
    def create_retrieval_chain(self):
        if not self.llm:
            return "Your LLM has not been created still please complete the preprocessing steps"
        if not self.retriever:
            return "Can't fetch data from the vector database"
        try:
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                retriever=self.retriever,
                return_source_documents=True,
                verbose=True
            )
            return "Your Q and A Retrieval Model has been created Successfully"
        except Exception as e5:
            return f"Your Q and A Retrieval Model has not been created: {e5}"
    
    def query(self, msg, chat_history):
        if not self.qa_chain:
            return "Your Retrieval QA chain has not been built yet, complete building that"
        try:
            result = self.qa_chain.invoke({'query': msg})
            answer = result['result']
            source_docs = result.get('source_documents', [])
            
            source = []
            for i, docs in enumerate(source_docs[:3]):
                source_info = f"**Source{i+1}:** {docs.metadata.get('source', 'Unknown')}\n"
                source_info += f"**Document Contents:** {docs.page_content[:200]}...\n"
                source.append(source_info)
            
            response = f"**Bot's Reply:** {answer}"
            if source:
                response += "\n**Sources:**\n" + "\n".join(source)
            
            return response, []
        except Exception as e6:
            return f"Error while Querying: {e6}", []

# Creating Object for the Class
rag_model = MultiRagSystem()

# Function interfaces for Flask app
def build_model(model_name):
    if not model_name.strip():
        model_name = 'microsoft/phi-1_5'
    status = rag_model.create_llm(model_name)
    return status

def load_files(files):
    if not files:
        return "Upload some files first"
    status = rag_model.process_files(files)
    return status

def create_vector_database():
    return rag_model.create_vdb()

def create_qa_retrieval_chain():
    return rag_model.create_retrieval_chain()

def ask_your_bot(msg, chat_history):
    response, _ = rag_model.query(msg, chat_history)
    return response