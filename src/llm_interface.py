import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class LLMInterface:
    """Wrapper around OpenAI API."""
    
    def __init__(self, model: str = "gpt-3.5-turbo"):
        self.model = model
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 500) -> str:
        """Generate text using OpenAI."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {str(e)}"

# Alternative: Use local LLM (if no OpenAI key)
class LocalLLMInterface:
    """Placeholder for local LLM (e.g., Ollama, HuggingFace)."""
    
    def __init__(self):
        print("Using local LLM (mock implementation)")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Return a mock response for testing."""
        return "This is a mock response. Replace with actual local LLM."