from langchain_core.documents import Document

class PurePythonRecursiveTextSplitter:
    """
    A pure Python implementation of a Recursive Character Text Splitter.
    Bypasses langchain_text_splitters and torch completely, avoiding DLL load crashes on Windows.
    Splits text recursively using delimiters to keep chunks under chunk_size with chunk_overlap.
    """
    def __init__(self, chunk_size=1000, chunk_overlap=200, separators=None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]

    def split_text(self, text):
        if not text:
            return []
            
        # Recursive splitting helper
        def _split(txt, separators):
            if len(txt) <= self.chunk_size:
                return [txt]
                
            if not separators:
                # Force chunking by character indices if no separators left
                chunks = []
                step = self.chunk_size - self.chunk_overlap
                if step <= 0:
                    step = self.chunk_size // 2
                for i in range(0, len(txt), step):
                    chunk = txt[i:i + self.chunk_size]
                    if chunk:
                        chunks.append(chunk)
                return chunks
                
            separator = separators[0]
            # Split the text by current separator
            if separator == "":
                # Character-level split
                parts = list(txt)
            else:
                parts = txt.split(separator)
                
            # If the separator is not present, skip it
            if len(parts) == 1:
                return _split(txt, separators[1:])
                
            # Otherwise, recursively split larger fragments
            results = []
            for part in parts:
                if len(part) <= self.chunk_size:
                    results.append(part)
                else:
                    results.extend(_split(part, separators[1:]))
            return results

        raw_parts = _split(text, self.separators)
        
        # Merge parts back into chunks using sliding window overlap
        final_chunks = []
        current_part_group = []
        current_len = 0
        
        for part in raw_parts:
            part_len = len(part)
            
            # If a single part exceeds chunk size (which should be rare with base separators), handle it
            if part_len > self.chunk_size:
                # Flush existing group first
                if current_part_group:
                    final_chunks.append(" ".join(current_part_group))
                    current_part_group = []
                    current_len = 0
                final_chunks.append(part)
                continue
                
            # If it fits in the current chunk
            if current_len + part_len + (1 if current_part_group else 0) <= self.chunk_size:
                current_part_group.append(part)
                current_len += part_len + (1 if len(current_part_group) > 1 else 0)
            else:
                # Flush the current chunk
                if current_part_group:
                    final_chunks.append(" ".join(current_part_group))
                    
                # Collect overlapping parts to start the next chunk
                overlap_parts = []
                overlap_len = 0
                for prev_part in reversed(current_part_group):
                    if overlap_len + len(prev_part) + (1 if overlap_parts else 0) <= self.chunk_overlap:
                        overlap_parts.insert(0, prev_part)
                        overlap_len += len(prev_part) + (1 if len(overlap_parts) > 1 else 0)
                    else:
                        break
                        
                current_part_group = overlap_parts + [part]
                current_len = sum(len(p) for p in current_part_group) + len(current_part_group) - 1

        if current_part_group:
            final_chunks.append(" ".join(current_part_group))
            
        return [c for c in final_chunks if c.strip()]

def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """
    Splits LangChain Document objects into smaller chunks using our pure Python recursive splitter.
    Appends chunk metadata to keep track of sources.
    """
    splitter = PurePythonRecursiveTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    
    source_indices = {}
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        if source not in source_indices:
            source_indices[source] = 0
            
        split_texts = splitter.split_text(doc.page_content)
        
        for txt in split_texts:
            # Copy original metadata
            meta = doc.metadata.copy()
            meta["chunk_index"] = source_indices[source]
            meta["char_count"] = len(txt)
            
            chunks.append(Document(page_content=txt, metadata=meta))
            source_indices[source] += 1
            
    return chunks
