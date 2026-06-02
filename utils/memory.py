import os
import json
import csv
from datetime import datetime

class ConversationMemory:
    """
    Manages session conversation memory, exports chat threads,
    and logs query-response execution metrics to a local audit file.
    """
    def __init__(self, log_dir="data", log_filename="query_log.csv"):
        self.log_dir = log_dir
        self.log_filepath = os.path.join(log_dir, log_filename)
        self.messages = []
        os.makedirs(self.log_dir, exist_ok=True)
        self._init_csv_log()

    def _init_csv_log(self):
        """
        Initializes the query log file with header columns if it doesn't exist.
        """
        if not os.path.exists(self.log_filepath):
            try:
                with open(self.log_filepath, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "timestamp", "query", "response_preview", 
                        "latency_sec", "avg_retrieval_confidence", 
                        "num_sources_retrieved", "provider"
                    ])
            except Exception as e:
                print(f"Error initializing CSV query log: {str(e)}")

    def add_message(self, role, content, metadata=None):
        """
        Appends a message to the active memory thread.
        """
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        self.messages.append(message)
        return message

    def clear(self):
        """Clears current active session messages."""
        self.messages = []

    def get_history_tuples(self):
        """
        Formats memory as a list of (role, content) tuples,
        useful for the retriever query rewriter.
        """
        return [(m["role"], m["content"]) for m in self.messages]

    def log_query_execution(self, query, response, latency_sec, avg_confidence, num_sources, provider):
        """
        Logs a single query's metrics into the local CSV audit file.
        """
        try:
            preview = response[:100].replace("\n", " ") + "..." if len(response) > 100 else response
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(self.log_filepath, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp, query, preview, 
                    round(latency_sec, 3), round(avg_confidence, 3), 
                    num_sources, provider
                ])
        except Exception as e:
            print(f"Error logging query execution metrics: {str(e)}")

    def export_as_json(self):
        """
        Exports the conversation thread as a JSON string.
        """
        return json.dumps(self.messages, indent=2)

    def export_as_txt(self):
        """
        Exports the conversation thread as a plain text string.
        """
        formatted = []
        formatted.append("="*50)
        formatted.append("Multi-Document RAG AI Assistant Chat Transcript")
        formatted.append(f"Exported on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        formatted.append("="*50 + "\n")
        
        for msg in self.messages:
            role_label = "User" if msg["role"] == "user" else "Assistant"
            formatted.append(f"[{msg['timestamp'][:19]}] {role_label}:")
            formatted.append(msg["content"])
            
            # Print sources if assistant has citations
            if msg["role"] == "assistant" and msg["metadata"].get("sources"):
                sources = msg["metadata"]["sources"]
                formatted.append("Sources cited:")
                for src in sources:
                    formatted.append(f" - {src}")
            formatted.append("-" * 30 + "\n")
            
        return "\n".join(formatted)

    def load_logged_metrics(self):
        """
        Loads the history of logged metrics from the CSV file as a Pandas DataFrame.
        """
        if os.path.exists(self.log_filepath):
            try:
                return pd.read_csv(self.log_filepath)
            except Exception:
                pass
        return None
