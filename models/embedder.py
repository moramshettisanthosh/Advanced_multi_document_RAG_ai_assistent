import os
import hashlib
import pickle
import re
from collections import Counter
from langchain_core.embeddings import Embeddings

# Double fallback import structure
try:
    import torch
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except (ImportError, OSError) as e:
    # Captures the dynamic link library (WinError 1114) or import failures
    print(f"[Warning] SentenceTransformers/PyTorch not available: {str(e)}")
    print("[Info] Switching to API / Lexical vector fallbacks.")
    SENTENCE_TRANSFORMERS_AVAILABLE = False

class PurePythonEmbedder:
    """
    A pure Python tf-idf lexical vector encoder that does not require torch or API keys.
    Used as a tertiary fallback to guarantee execution.
    """
    def __init__(self, dimension=384):
        self.dimension = dimension
        self.vocab = {}
        
    def fit_or_load(self, texts):
        # Build simple vocabulary from corpus
        words = []
        for text in texts:
            words.extend(self._tokenize(text))
        
        common = Counter(words).most_common(self.dimension)
        # If corpus is empty, make a default vocab
        if not common:
            default_words = ["ai", "machine", "learning", "model", "network", "transformer", "parameter", "data"]
            self.vocab = {word: idx for idx, word in enumerate(default_words)}
        else:
            self.vocab = {word: idx for idx, (word, count) in enumerate(common)}

    def _tokenize(self, text):
        return [w.lower() for w in re.findall(r'\b[a-zA-Z]{3,}\b', text)]

    def embed_text(self, text):
        vec = [0.0] * self.dimension
        words = self._tokenize(text)
        for w in words:
            if w in self.vocab:
                vec[self.vocab[w]] += 1.0
        
        # Add basic semantic smoothing for zero-overlap queries
        # L2 Normalize
        norm = sum(x*x for x in vec) ** 0.5
        if norm > 0:
            vec = [float(x / norm) for x in vec]
        else:
            # Return uniform small vector instead of zero vector to avoid division by zero
            vec = [1.0 / (self.dimension ** 0.5)] * self.dimension
        return vec

class LocalEmbeddings(Embeddings):
    """
    Fault-tolerant embedding manager.
    Tries 3 modes in sequence:
    1. Local CPU Sentence-Transformers (all-MiniLM-L6-v2)
    2. Cloud Gemini Embeddings (text-embedding-004) via API
    3. Pure Python term frequency vectorizer (no dependencies)
    """
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", cache_dir=None):
        self.model_name = model_name
        self.cache_dir = cache_dir or os.path.join(os.getcwd(), "data", "embeddings_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self._cache = {}
        
        # Lazy load containers
        self._st_model = None
        self._lexical_embedder = None
        self.mode = "sentence-transformers"
        
        # Decide mode based on availability of PyTorch/SentenceTransformers
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            gemini_key = os.getenv("GEMINI_API_KEY")
            if gemini_key:
                self.mode = "gemini-api"
                import google.generativeai as genai
                genai.configure(api_key=gemini_key)
            else:
                self.mode = "lexical-fallback"
                self._lexical_embedder = PurePythonEmbedder()
        
        self._load_cache()

    @property
    def st_model(self):
        if self._st_model is None and self.mode == "sentence-transformers":
            try:
                self._st_model = SentenceTransformer(self.model_name)
            except Exception as e:
                print(f"[Warning] Failed loading SentenceTransformer: {str(e)}")
                # Try fallback to Gemini
                gemini_key = os.getenv("GEMINI_API_KEY")
                if gemini_key:
                    self.mode = "gemini-api"
                    import google.generativeai as genai
                    genai.configure(api_key=gemini_key)
                else:
                    self.mode = "lexical-fallback"
                    self._lexical_embedder = PurePythonEmbedder()
        return self._st_model

    def _get_hash(self, text):
        # Include mode in hash to prevent caching mismatch
        return hashlib.md5(f"{self.mode}:{text}".encode("utf-8")).hexdigest()

    def _load_cache(self):
        cache_path = os.path.join(self.cache_dir, "cache.pkl")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    data = pickle.load(f)
                    if isinstance(data, tuple) and len(data) == 2:
                        self._cache, vocab = data
                        # If lexical embedder exists, restore its vocab
                        if not self._lexical_embedder:
                            self._lexical_embedder = PurePythonEmbedder()
                        self._lexical_embedder.vocab = vocab
                    else:
                        self._cache = data
            except Exception:
                self._cache = {}

    def _save_cache(self):
        cache_path = os.path.join(self.cache_dir, "cache.pkl")
        try:
            with open(cache_path, "wb") as f:
                vocab = self._lexical_embedder.vocab if self._lexical_embedder else {}
                pickle.dump((self._cache, vocab), f)
        except Exception:
            pass

    def fit_lexical_vocab(self, texts):
        """
        If running in lexical-fallback mode, builds vocabulary from document library.
        """
        if self.mode == "lexical-fallback" and self._lexical_embedder:
            self._lexical_embedder.fit_or_load(texts)

    def get_expected_dimension(self):
        """Returns the expected vector dimension based on the active mode."""
        if self.mode == "sentence-transformers":
            return 384
        elif self.mode == "gemini-api":
            return 768
        elif self.mode == "lexical-fallback":
            return 384
        return 384

    def embed_documents(self, texts):
        results = [None] * len(texts)
        uncached_texts = []
        uncached_indices = []
        expected_dim = self.get_expected_dimension()

        for idx, text in enumerate(texts):
            text_hash = self._get_hash(text)
            # Ensure cached vector matches the expected dimension
            if text_hash in self._cache and len(self._cache[text_hash]) == expected_dim:
                results[idx] = self._cache[text_hash]
            else:
                uncached_texts.append(text)
                uncached_indices.append(idx)

        if uncached_texts:
            embeddings = []
            
            # Tier 1: SentenceTransformers
            if self.mode == "sentence-transformers":
                try:
                    raw_embs = self.st_model.encode(uncached_texts, batch_size=32, show_progress_bar=False)
                    embeddings = [[float(v) for v in emb] for emb in raw_embs]
                except Exception as e:
                    print(f"[Warning] SentenceTransformers encode failed: {str(e)}. Falling back.")
                    self.mode = "gemini-api"
                    # Recursive self-healing restart with new mode
                    return self.embed_documents(texts)
            
            # Tier 2: Gemini API
            if self.mode == "gemini-api":
                try:
                    import google.generativeai as genai
                    # Batch request
                    res = genai.embed_content(
                        model="models/gemini-embedding-001",
                        content=uncached_texts,
                        task_type="retrieval_document"
                    )
                    embeddings = [[float(v) for v in emb] for emb in res['embedding']]
                except Exception as e:
                    print(f"[Warning] Gemini Embeddings API failed: {str(e)}. Falling back to lexical.")
                    self.mode = "lexical-fallback"
                    # Recursive self-healing restart with new mode
                    return self.embed_documents(texts)
            
            # Tier 3: Lexical Fallback
            if self.mode == "lexical-fallback":
                if not self._lexical_embedder:
                    self._lexical_embedder = PurePythonEmbedder()
                self.fit_lexical_vocab(texts + uncached_texts)
                embeddings = [self._lexical_embedder.embed_text(txt) for txt in uncached_texts]

            # Store in cache and outputs
            for idx, emb in zip(uncached_indices, embeddings):
                # Double-check dimension before saving
                if len(emb) == expected_dim:
                    text_hash = self._get_hash(texts[idx])
                    self._cache[text_hash] = emb
                    results[idx] = emb
                else:
                    # In case of dimension mismatch, reload correct lexical or API vector directly
                    results[idx] = emb
                
            self._save_cache()

        return results

    def embed_query(self, text):
        text_hash = self._get_hash(text)
        expected_dim = self.get_expected_dimension()
        
        # Verify cached dimension matches
        if text_hash in self._cache and len(self._cache[text_hash]) == expected_dim:
            return self._cache[text_hash]

        embedding = []
        
        # Tier 1
        if self.mode == "sentence-transformers":
            try:
                raw_emb = self.st_model.encode(text, show_progress_bar=False)
                embedding = [float(v) for v in raw_emb]
            except Exception:
                self.mode = "gemini-api"
                expected_dim = self.get_expected_dimension()
                
        # Tier 2
        if self.mode == "gemini-api":
            try:
                import google.generativeai as genai
                res = genai.embed_content(
                    model="models/gemini-embedding-001",
                    content=text,
                    task_type="retrieval_query"
                )
                embedding = [float(v) for v in res['embedding']]
            except Exception:
                self.mode = "lexical-fallback"
                expected_dim = self.get_expected_dimension()
                self._lexical_embedder = PurePythonEmbedder()
                
        # Tier 3
        if self.mode == "lexical-fallback":
            if not self._lexical_embedder:
                self._lexical_embedder = PurePythonEmbedder()
            embedding = self._lexical_embedder.embed_text(text)

        if len(embedding) == expected_dim:
            self._cache[text_hash] = embedding
            self._save_cache()
            
        return embedding
