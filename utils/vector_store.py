import os
from langchain_community.vectorstores import FAISS

def create_vector_store(chunks, embedding_model, save_path="vectorstore"):
    """
    Creates a new FAISS vector database from document chunks, embeds them using
    the provided embedding model, and saves the index to disk.
    """
    try:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else save_path, exist_ok=True)
        db = FAISS.from_documents(chunks, embedding_model)
        db.save_local(save_path)
        return db
    except Exception as e:
        print(f"Error creating vector store: {str(e)}")
        raise e

def load_vector_store(save_path="vectorstore", embedding_model=None):
    """
    Loads a FAISS index from disk.
    Requires allow_dangerous_deserialization=True since it's a local index.
    """
    if not embedding_model:
        raise ValueError("Embedding model must be provided to load vector store.")
        
    index_file = os.path.join(save_path, "index.faiss")
    if os.path.exists(index_file):
        try:
            db = FAISS.load_local(save_path, embedding_model, allow_dangerous_deserialization=True)
            return db
        except Exception as e:
            print(f"Error loading vector store from {save_path}: {str(e)}")
            return None
    return None

def add_to_vector_store(chunks, db, save_path="vectorstore"):
    """
    Appends new chunks to an existing FAISS database and saves the updated index.
    """
    try:
        db.add_documents(chunks)
        db.save_local(save_path)
        return db
    except Exception as e:
        print(f"Error adding documents to vector store: {str(e)}")
        return db

def semantic_search(db, query, k=5, score_threshold=0.0):
    """
    Runs similarity search on the FAISS database.
    Returns a list of tuples (Document, score) where score is the L2 distance.
    Translates FAISS L2 distance to standard similarity confidence if helpful.
    """
    try:
        # FAISS search returns L2 distance. Higher means less similar.
        # We can also use similarity_search_with_relevance_scores which handles mapping.
        results = db.similarity_search_with_score(query, k=k)
        
        # Filter by threshold if needed. Note that for FAISS distance, 0 is perfect match.
        # However, we can filter or just return raw results.
        return results
    except Exception as e:
        print(f"Error in semantic search: {str(e)}")
        return []
