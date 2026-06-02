import os
from dotenv import load_dotenv
from utils.vector_store import create_vector_store, load_vector_store
from utils.doc_loader import load_all_documents
from utils.text_splitter import split_documents
from models.embedder import LocalEmbeddings

load_dotenv()
print('CWD:', os.getcwd())
print('Loading documents from documents/ ...')
docs, stats = load_all_documents('documents')
print('Loaded documents:', stats['success_count'], 'files')
if not docs:
    raise SystemExit('No documents loaded; please add files to the documents/ directory.')
print('Splitting documents into chunks...')
chunks = split_documents(docs)
print('Total chunks:', len(chunks))
embedder = LocalEmbeddings()
print('Initializing embedding model:', type(embedder).__name__)
print('Building FAISS index...')
db = create_vector_store(chunks, embedder, 'vectorstore')
print('FAISS index created in vectorstore/')
loaded = load_vector_store('vectorstore', embedder)
print('Reloaded index successfully:', loaded is not None)
