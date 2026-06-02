import os
import docx2txt
from pypdf import PdfReader
from langchain_core.documents import Document

def load_single_document(filepath):
    """
    Loads a single document based on its extension (pdf, docx, txt).
    Handles corruption and encoding issues safely. Returns a list of LangChain Document objects.
    """
    ext = os.path.splitext(filepath)[1].lower()
    filename = os.path.basename(filepath)
    file_size = os.path.getsize(filepath)
    
    metadata = {
        "source": filename,
        "path": filepath,
        "file_size": file_size,
        "file_type": ext.replace(".", "")
    }

    documents = []

    try:
        if ext == ".txt":
            # Read text file with encoding fallbacks
            content = ""
            for encoding in ("utf-8", "latin-1", "cp1252"):
                try:
                    with open(filepath, "r", encoding=encoding) as f:
                        content = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            if content:
                documents.append(Document(page_content=content, metadata=metadata))
                
        elif ext == ".pdf":
            # Extract PDF using pypdf reader directly for robustness and direct metadata tracking
            reader = PdfReader(filepath)
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    page_metadata = metadata.copy()
                    page_metadata["page"] = page_num + 1
                    documents.append(Document(page_content=text, metadata=page_metadata))
                    
        elif ext == ".docx":
            # Extract DOCX using docx2txt
            text = docx2txt.process(filepath)
            if text.strip():
                documents.append(Document(page_content=text, metadata=metadata))
        else:
            # Skip unsupported format
            pass
            
    except Exception as e:
        print(f"Error loading file {filepath}: {str(e)}")
        # Return empty list, skipping the corrupted file
        return []
        
    return documents

def load_all_documents(docs_dir):
    """
    Scans docs_dir, loads all TXT, PDF, and DOCX files.
    Returns:
        loaded_docs (list of Document): All loaded page/file documents.
        loaded_stats (dict): stats on success/error counts.
    """
    loaded_docs = []
    stats = {
        "total_files_found": 0,
        "success_count": 0,
        "error_count": 0,
        "skipped_count": 0,
        "files": []
    }
    
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir)
        return loaded_docs, stats
        
    for file in os.listdir(docs_dir):
        filepath = os.path.join(docs_dir, file)
        if os.path.isdir(filepath):
            continue
            
        ext = os.path.splitext(file)[1].lower()
        if ext not in (".txt", ".pdf", ".docx"):
            stats["skipped_count"] += 1
            continue
            
        stats["total_files_found"] += 1
        docs = load_single_document(filepath)
        
        if docs:
            loaded_docs.extend(docs)
            stats["success_count"] += 1
            stats["files"].append({
                "name": file,
                "size_kb": round(os.path.getsize(filepath) / 1024, 2),
                "chunks_count": len(docs)
            })
        else:
            stats["error_count"] += 1
            
    return loaded_docs, stats
