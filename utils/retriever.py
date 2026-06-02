import re
from langchain_core.documents import Document

class AdvancedRetriever:
    """
    Advanced Retriever for multi-document RAG.
    Supports:
    1. Standalone Query Rewriting (Context-aware retrieval using history)
    2. Multi-Query Expansion (Generating search variations)
    3. Similarity Score Normalization & Threshold Filtering
    4. Result deduplication and ranking
    """
    def __init__(self, db, llm_manager=None):
        self.db = db
        self.llm_manager = llm_manager

    def rewrite_query(self, query, history):
        """
        Uses LLM to rewrite a conversational query into a standalone query
        by incorporating prior chat context.
        """
        if not history or not self.llm_manager or not self.llm_manager.is_configured():
            return query

        # Format history for prompt
        history_str = ""
        for role, text in history[-5:]: # Look at last 5 turns
            history_str += f"{role.upper()}: {text}\n"

        prompt = (
            f"Given the following conversation history and a follow-up question, "
            f"rephrase the follow-up question to be a standalone search query that "
            f"contains all necessary context from the conversation.\n\n"
            f"Conversation History:\n{history_str}\n"
            f"Follow-up Question: {query}\n\n"
            f"Standalone Query (Return only the query text, nothing else):"
        )
        
        system_instruction = "You are a search query optimizer. Output only the final optimized query."
        standalone_query = self.llm_manager.generate(prompt, system_instruction=system_instruction)
        
        # Clean response in case LLM added quotes
        standalone_query = standalone_query.strip().strip('"').strip("'")
        return standalone_query if standalone_query else query

    def expand_query(self, query):
        """
        Generates 3 query variations using the LLM to search for different facets of the topic.
        """
        queries = [query]
        if not self.llm_manager or not self.llm_manager.is_configured():
            return queries

        prompt = (
            f"You are a scientific search optimizer. Given the following search query, "
            f"generate exactly 3 alternative search queries that represent different ways of "
            f"phrasing or searching for the same research concept.\n\n"
            f"Original Query: {query}\n\n"
            f"Provide exactly 3 numbered queries (one per line, starting with 1., 2., 3.). "
            f"Do not write any introductory or concluding text."
        )

        system_instruction = "You are a scientific search optimizer. Return a numbered list of exactly 3 queries."
        response = self.llm_manager.generate(prompt, system_instruction=system_instruction)
        
        # Parse the queries
        lines = response.strip().split("\n")
        expanded = []
        for line in lines:
            line = line.strip()
            # Match formats like "1. Query", "1) Query", or just text
            match = re.match(r"^\d+[\.\)\s]+(.*)$", line)
            if match:
                q_text = match.group(1).strip().strip('"').strip("'")
                if q_text:
                    expanded.append(q_text)
            elif line and not line.startswith("[") and not line.startswith("Error"):
                expanded.append(line.strip('"').strip("'"))
                
        if expanded:
            # Keep original query as first option, add up to 2 unique alternatives
            for eq in expanded:
                if eq.lower() != query.lower() and eq not in queries:
                    queries.append(eq)
                    if len(queries) >= 3:
                        break
        return queries

    def retrieve(self, query, k=5, use_multi_query=False, score_threshold=0.0, history=None):
        """
        Performs retrieval:
        1. Optionally rewrites query with history.
        2. Optionally runs multi-query expansion.
        3. Fetches top-k chunks from FAISS for each query.
        4. Translates L2 distance to confidence score: score = max(0, 1 - (L2_dist / 2.0)).
        5. Deduplicates and ranks retrieved chunks.
        """
        if not self.db:
            return []

        # Step 1: Context-aware query rewriting
        standalone_query = self.rewrite_query(query, history) if history else query

        # Step 2: Multi-query expansion
        search_queries = self.expand_query(standalone_query) if use_multi_query else [standalone_query]

        # Step 3: Run searches and pool results
        pooled_results = {}
        
        for s_query in search_queries:
            results = self.db.similarity_search_with_score(s_query, k=k)
            
            for doc, distance in results:
                # FAISS returns L2 distance.
                # Cosine similarity approximation for L2 normalized vectors: Cos = 1 - (L2^2 / 2)
                # For standard FAISS distance (often distance is L2), we can approximate confidence:
                # Let's map L2 distance to confidence: confidence = 1.0 - (distance / 2.0)
                confidence = float(max(0.0, min(1.0, 1.0 - (distance / 2.0))))
                
                # Check threshold
                if confidence < score_threshold:
                    continue
                    
                # Deduplicate by page_content + source
                unique_key = (doc.page_content, doc.metadata.get("source", ""))
                
                if unique_key in pooled_results:
                    # Keep the higher confidence score
                    pooled_results[unique_key]["confidence"] = max(pooled_results[unique_key]["confidence"], confidence)
                else:
                    pooled_results[unique_key] = {
                        "doc": doc,
                        "confidence": confidence
                    }

        # Step 4: Sort by confidence and return top-k
        sorted_results = sorted(pooled_results.values(), key=lambda x: x["confidence"], reverse=True)
        
        # Format return list: list of dicts with 'doc' and 'confidence'
        final_results = sorted_results[:k]
        return final_results
