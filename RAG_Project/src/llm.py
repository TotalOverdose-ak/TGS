"""
LLM Integration Module
=======================
Integrates Groq API for lightning-fast answer generation.

Groq is used because:
- Free API with extremely fast inference
- Supports powerful open-source models like Llama-3
- Easy Python SDK
- No local GPU required

Setup: Get free API key at https://console.groq.com/keys
"""

import os
import time
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Default model (llama-3.1-8b-instant is fast and capable)
DEFAULT_MODEL = "llama-3.1-8b-instant"


class LLMGenerator:
    """
    LLM-based answer generator using Groq API.
    
    Takes retrieved context and user query to generate
    accurate, grounded answers with source citations.
    
    Usage:
        llm = LLMGenerator(api_key="your-key")
        answer = llm.generate_answer(query, context)
    """
    
    def __init__(self, api_key: str = None, model_name: str = DEFAULT_MODEL):
        """
        Initialize the Groq LLM.
        
        Args:
            api_key: Groq API key. If None, reads from GROQ_API_KEY env var
            model_name: Groq model to use
        """
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "Groq API key not found! Please either:\n"
                "1. Pass api_key parameter, or\n"
                "2. Set GROQ_API_KEY in your .env file\n"
                "Get a free key at: https://console.groq.com/keys"
            )
        
        # Configure the API client
        self.client = Groq(api_key=self.api_key)
        self.model_name = model_name
        
        # System instruction for RAG
        self.system_prompt = """You are a helpful AI assistant that answers questions based ONLY on the provided context from uploaded documents.

RULES:
1. Answer ONLY based on the provided context. Do not use any external knowledge.
2. If the context does not contain enough information to answer the question, say: "I could not find sufficient information in the uploaded documents to answer this question."
3. Always cite the source document and page number when available.
4. Be concise but thorough in your answers.
5. If the question is ambiguous, provide the most relevant interpretation based on the context.
6. Format your answer in a clear, readable way using bullet points or numbered lists when appropriate."""
    
    def generate_answer(self, query: str, context: str, max_retries: int = 3) -> str:
        """
        Generate an answer using the LLM based on retrieved context.
        Includes automatic retry with exponential backoff for rate limits.
        
        Args:
            query: User's question
            context: Retrieved context from the retriever module
            max_retries: Maximum number of retry attempts
            
        Returns:
            Generated answer string
        """
        user_prompt = f"""CONTEXT FROM DOCUMENTS:
{context}

USER QUESTION: {query}

Please provide a detailed answer based on the above context. Include source references where applicable."""
        
        last_error = None
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": self.system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        }
                    ],
                    model=self.model_name,
                )
                
                if response and response.choices and response.choices[0].message.content:
                    return response.choices[0].message.content
                else:
                    return "I was unable to generate a response. Please try rephrasing your question."
                    
            except Exception as e:
                last_error = str(e)
                error_upper = last_error.upper()
                
                # Don't retry auth errors
                if "API_KEY" in error_upper or "AUTHENTICATION" in error_upper or "UNAUTHORIZED" in error_upper:
                    return "❌ API Key Error: Please check your Groq API key is valid. Get a free key at https://console.groq.com/keys"
                
                # Retry on rate limit / quota errors
                if "RATE" in error_upper or "429" in last_error or "LIMIT" in error_upper:
                    if attempt < max_retries - 1:
                        wait_time = 2 ** (attempt + 1)  # 2s, 4s, 8s
                        time.sleep(wait_time)
                        continue
                    else:
                        return f"⚠️ Rate limit reached after multiple retries. Error: {last_error}"
                
                # Other errors - don't retry
                return f"❌ Error generating response: {last_error}"
        
        return f"❌ Failed after {max_retries} attempts: {last_error}"
    
    def get_model_info(self) -> dict:
        """
        Get information about the current LLM model.
        
        Returns:
            Dictionary with model details
        """
        return {
            'model_name': self.model_name,
            'provider': 'Groq',
            'api_key_configured': bool(self.api_key),
        }
