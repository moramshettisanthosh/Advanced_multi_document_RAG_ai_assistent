import os
import google.generativeai as genai
from openai import OpenAI
from groq import Groq

class LLMManager:
    """
    Unified manager for executing LLM queries across Gemini, OpenAI, and Groq.
    Enforces grounding instructions to prevent hallucinations.
    """
    def __init__(self, provider="gemini", api_key=None, model_name=None):
        self.provider = provider.lower()
        self.api_key = api_key
        
        # Load API keys from environment if not provided
        if not self.api_key:
            if self.provider == "gemini":
                self.api_key = os.getenv("GEMINI_API_KEY")
            elif self.provider == "openai":
                self.api_key = os.getenv("OPENAI_API_KEY")
            elif self.provider == "groq":
                self.api_key = os.getenv("GROQ_API_KEY")

        # Set default models
        if model_name:
            self.model_name = model_name
        else:
            if self.provider == "gemini":
                self.model_name = "gemini-1.5-flash"
            elif self.provider == "openai":
                self.model_name = "gpt-4o-mini"
            elif self.provider == "groq":
                self.model_name = "llama3-8b-8192"
            else:
                self.model_name = ""

        # Initialize clients
        self.client = None
        self._init_client()

    def _init_client(self):
        if not self.api_key:
            return # Will be validated when generating responses

        try:
            if self.provider == "gemini":
                genai.configure(api_key=self.api_key)
            elif self.provider == "openai":
                self.client = OpenAI(api_key=self.api_key)
            elif self.provider == "groq":
                self.client = Groq(api_key=self.api_key)
        except Exception as e:
            raise ValueError(f"Failed to initialize {self.provider} client: {str(e)}")

    def is_configured(self):
        """Checks if the LLM provider is successfully configured with an API key."""
        return self.api_key is not None and len(self.api_key.strip()) > 0

    def generate(self, prompt, system_instruction=None, temperature=0.1, max_tokens=1000):
        """
        Generates text using the selected model. Enforces system instructions.
        """
        if not self.is_configured():
            raise ValueError(f"API key for provider '{self.provider}' is not configured. Please set it in the environment or sidebar.")

        # Default grounding instructions if none provided
        if not system_instruction:
            system_instruction = (
                "You are an Artificial Intelligence and Machine Learning Research Assistant.\n"
                "Your objective is to answer the user's questions based ONLY on the provided document contexts.\n"
                "Strictly follow these rules:\n"
                "1. Base your answer solely on the retrieved contexts. Do NOT extrapolate or assume.\n"
                "2. If the context does not contain the answer, clearly state: 'I cannot find the answer in the provided documents.'\n"
                "3. Cite your sources directly using the file names (e.g. [paper_01_scaling_laws.txt]) at the end of sentences that use facts from those documents.\n"
                "4. Maintain a scientific, objective, and professional academic tone."
            )

        try:
            if self.provider == "gemini":
                # Using google-generativeai SDK
                model = genai.GenerativeModel(
                    model_name=self.model_name,
                    system_instruction=system_instruction
                )
                config = genai.types.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens
                )
                response = model.generate_content(prompt, generation_config=config)
                return response.text
                
            elif self.provider == "openai":
                # Using openai SDK
                messages = [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ]
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return response.choices[0].message.content
                
            elif self.provider == "groq":
                # Using groq SDK
                messages = [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ]
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return response.choices[0].message.content
            else:
                raise ValueError(f"Unsupported LLM provider: {self.provider}")
        except Exception as e:
            return f"Error during generation via {self.provider}: {str(e)}"
