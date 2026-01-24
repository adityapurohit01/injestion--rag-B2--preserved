"""
Embedding client using OpenRouter API for text-embedding-3-large.
"""
import os
import time
from typing import List
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class EmbeddingClient:
    """Client for generating embeddings via OpenRouter (OpenAI-compatible)"""
    
    # Model -> dimensions mapping
    MODEL_DIMENSIONS = {
        "openai/text-embedding-3-large": 3072,
        "openai/text-embedding-3-small": 1536,
        "openai/text-embedding-ada-002": 1536,
    }
    
    def __init__(self, model: str = None):
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is required. "
                           "Please set it in your .env file or environment.")
        
        self.model = model or os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-large")
        
        # OpenRouter uses OpenAI-compatible API
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1"
        )
        
        # Get dimensions for the model, default to 3072 for unknown models
        self.dimensions = self.MODEL_DIMENSIONS.get(self.model, 3072)
    
    def get_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        text = text.replace("\n", " ").strip()
        if not text:
            return [0.0] * self.dimensions
        
        for attempt in range(3):
            try:
                response = self.client.embeddings.create(
                    input=text,
                    model=self.model
                )
                return response.data[0].embedding
            except Exception as e:
                if attempt == 2:
                    print(f"Embedding error: {e}")
                    return [0.0] * self.dimensions
                time.sleep(1)
        return [0.0] * self.dimensions
    
    def get_embeddings_batch(self, texts: List[str], batch_size: int = 50) -> List[List[float]]:
        """Generate embeddings for multiple texts in batches"""
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch = [t.replace("\n", " ").strip() if t else "" for t in batch]
            
            # Filter out empty strings
            valid_batch = [(idx, t) for idx, t in enumerate(batch) if t]
            
            if not valid_batch:
                all_embeddings.extend([[0.0] * self.dimensions] * len(batch))
                continue
            
            for attempt in range(3):
                try:
                    response = self.client.embeddings.create(
                        input=[t for _, t in valid_batch],
                        model=self.model
                    )
                    
                    # Map results back to original positions
                    result_map = {valid_batch[j][0]: response.data[j].embedding 
                                  for j in range(len(valid_batch))}
                    
                    for idx in range(len(batch)):
                        if idx in result_map:
                            all_embeddings.append(result_map[idx])
                        else:
                            all_embeddings.append([0.0] * self.dimensions)
                    break # Success
                    
                except Exception as e:
                    if attempt == 2:
                        print(f"Batch embedding error at index {i}: {e}")
                        all_embeddings.extend([[0.0] * self.dimensions] * len(batch))
                    time.sleep(1)
        
        return all_embeddings
