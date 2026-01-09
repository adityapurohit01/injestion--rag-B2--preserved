"""
Vision Language Model client using OpenRouter API.
Supports Qwen VL for image understanding and DeepSeek for text completion.
"""
import os
import base64
from typing import Optional
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class VLMClient:
    """Client for vision-language and text completion operations via OpenRouter"""
    
    def __init__(self):
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is required. "
                           "Please set it in your .env file or environment.")
        
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1"
        )
        
        # Model configuration from environment
        self.vlm_model = os.getenv("VLM_MODEL", "qwen/qwen2.5-vl-72b-instruct")
        self.llm_model = os.getenv("LLM_MODEL", "deepseek/deepseek-v3.2-exp")
    
    def encode_image(self, image_path: str) -> str:
        """Encode image to base64"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    def describe_image(self, image_path: str, context: str = "") -> str:
        """
        Generate detailed description of an educational image using Qwen VL.
        
        Args:
            image_path: Path to the image file
            context: Surrounding text context for better understanding
        
        Returns:
            Detailed description of the image content
        """
        base64_image = self.encode_image(image_path)
        
        # Determine image type
        ext = image_path.lower().split('.')[-1]
        mime_type = {
            'png': 'image/png',
            'jpg': 'image/jpeg',
            'jpeg': 'image/jpeg',
            'gif': 'image/gif',
            'webp': 'image/webp'
        }.get(ext, 'image/png')
        
        system_prompt = """You are an expert at analyzing educational textbook images.
For each image, provide:
1. A clear description of what the image shows
2. All text/labels visible in the image
3. Mathematical concepts illustrated
4. How it relates to the surrounding context

Be precise and educational in your description."""
        
        user_content = [
            {
                "type": "text",
                "text": f"Describe this educational image. Context: {context}" if context else "Describe this educational image in detail."
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{base64_image}"
                }
            }
        ]
        
        try:
            response = self.client.chat.completions.create(
                model=self.vlm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                max_tokens=500,
                extra_headers={
                    "HTTP-Referer": "https://math-rag.local",
                    "X-Title": "Math-RAG System"
                }
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"VLM error for {image_path}: {e}")
            return f"Image at {image_path}"
    
    def extract_formula_latex(self, image_path: str) -> str:
        """Extract LaTeX from a formula image using Qwen VL"""
        base64_image = self.encode_image(image_path)
        
        ext = image_path.lower().split('.')[-1]
        mime_type = 'image/png' if ext == 'png' else 'image/jpeg'
        
        try:
            response = self.client.chat.completions.create(
                model=self.vlm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "Extract the mathematical formula from this image and return ONLY the LaTeX code. No explanation, just the LaTeX."
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Extract LaTeX:"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime_type};base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=200,
                extra_headers={
                    "HTTP-Referer": "https://math-rag.local",
                    "X-Title": "Math-RAG System"
                }
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Formula extraction error: {e}")
            return ""
    
    def complete_text(self, prompt: str, system_prompt: str = "") -> str:
        """Generate text completion using DeepSeek for RAG answers"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = self.client.chat.completions.create(
                model=self.llm_model,
                messages=messages,
                max_tokens=1000,
                extra_headers={
                    "HTTP-Referer": "https://math-rag.local",
                    "X-Title": "Math-RAG System"
                }
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Text completion error: {e}")
            return f"Error generating response: {e}"
