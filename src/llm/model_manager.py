"""
LLM Manager Module
Loads and manages Large Language Models using HuggingFace Transformers.

Features:
    - Local model loading (TinyLlama, Mistral, Phi, etc.)
    - GPU/CPU auto-detection with memory optimization
    - Chat-style conversation support
    - Streaming text generation
    - Configurable generation parameters
    - Context-aware response generation for RAG
"""

from typing import List, Dict, Optional, Generator
import time
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)


class LLMManager:
    """
    Manages Large Language Model loading and text generation.
    
    Supports multiple open-source models that run locally.
    Optimized for both GPU and CPU inference.
    
    Usage:
        llm = LLMManager(model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        response = llm.generate("What is AI?")
        response = llm.chat([{"role": "user", "content": "Hello!"}])
    """
    
    # Model configurations
    MODEL_CONFIGS = {
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
            "chat_template": "chatml",
            "max_context": 2048,
            "recommended_max_tokens": 512,
        },
        "microsoft/phi-2": {
            "chat_template": "phi",
            "max_context": 2048,
            "recommended_max_tokens": 256,
        },
        "mistralai/Mistral-7B-Instruct-v0.2": {
            "chat_template": "mistral",
            "max_context": 8192,
            "recommended_max_tokens": 512,
        },
    }
    
    def __init__(
        self,
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        cache_dir: Optional[str] = None,
        device: Optional[str] = None,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        max_new_tokens: int = 150,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
    ):
        """
        Initialize LLMManager.
        
        Args:
            model_name: HuggingFace model name.
            cache_dir: Directory to cache downloaded models.
            device: 'cuda', 'cpu', or None for auto-detection.
            load_in_8bit: Use 8-bit quantization (saves GPU memory).
            load_in_4bit: Use 4-bit quantization (saves more memory).
            max_new_tokens: Maximum tokens to generate.
            temperature: Randomness (0.0 = deterministic, 1.0 = random).
            top_p: Nucleus sampling threshold.
            top_k: Top-k sampling limit.
            repetition_penalty: Penalty for repeating tokens.
        """
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.load_in_8bit = load_in_8bit
        self.load_in_4bit = load_in_4bit
        
        # Generation parameters
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        
        # Model components
        self._tokenizer = None
        self._model = None
        self._device = device
        self._total_generations = 0
        self._total_tokens_generated = 0
        
        print(f"🦙 LLMManager initializing...")
        print(f"   Model: {model_name}")
        
        # Load model
        self._load_model()
    
    # ── Model Loading ──────────────────────────────────────────
    
    def _detect_device(self) -> str:
        """Detect the best available device."""
        if torch.cuda.is_available():
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"   🎮 GPU detected: {torch.cuda.get_device_name(0)}")
            print(f"      VRAM: {gpu_mem:.1f} GB")
            return "cuda"
        else:
            print("   💻 No GPU found, using CPU")
            return "cpu"
    
    def _load_model(self):
        """Load the model and tokenizer."""
        start_time = time.time()
        
        # Detect device
        if self._device is None:
            self._device = self._detect_device()
        
        # Load tokenizer
        print(f"   📦 Loading tokenizer...")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            trust_remote_code=True,
        )
        
        # Ensure pad token exists
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        
        # Configure model loading
        print(f"   📦 Loading model weights...")
        print(f"      ⏳ This may take a few minutes on first run...")
        
        model_kwargs = {
            "cache_dir": self.cache_dir,
            "trust_remote_code": True,
        }
        
        # Quantization config (GPU only)
        if self.load_in_4bit and self._device == "cuda":
            print(f"      Using 4-bit quantization (saves ~75% memory)")
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            model_kwargs["device_map"] = "auto"
        elif self.load_in_8bit and self._device == "cuda":
            print(f"      Using 8-bit quantization (saves ~50% memory)")
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
            )
            model_kwargs["device_map"] = "auto"
        elif self._device == "cuda":
            model_kwargs["torch_dtype"] = torch.float16
            model_kwargs["device_map"] = "auto"
        else:
            # CPU mode
            model_kwargs["torch_dtype"] = torch.float32
            model_kwargs["low_cpu_mem_usage"] = True
        
        # Load model
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs,
        )
        
        # Move to device if not using device_map
        if "device_map" not in model_kwargs:
            self._model = self._model.to(self._device)
        
        # Set to evaluation mode
        self._model.eval()
        
        elapsed = time.time() - start_time
        
        print(f"   ✅ Model loaded in {elapsed:.1f}s")
        print(f"   📊 Device: {self._device}")
        
        # Memory info
        if self._device == "cuda":
            mem_used = torch.cuda.memory_allocated() / 1e9
            print(f"   📊 GPU Memory used: {mem_used:.2f} GB")
    
    # ── Core Generation Method ─────────────────────────────────
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> str:
        """
        Generate response from chat messages.
        
        Args:
            messages: List of {"role": "system/user/assistant", "content": "..."}.
            max_new_tokens: Override default max tokens.
            temperature: Override default temperature.
            
        Returns:
            Assistant's response text.
        """
        # Apply chat template
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        # Tokenize input
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(self._device)
        
        input_length = inputs["input_ids"].shape[1]
        
        # Generation parameters
        gen_tokens = max_new_tokens or self.max_new_tokens
        gen_temp = temperature or self.temperature
        
        # Generate
        start_time = time.time()
        
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=gen_tokens,
                temperature=gen_temp,
                top_p=self.top_p,
                top_k=self.top_k,
                repetition_penalty=self.repetition_penalty,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        
        # Decode only the NEW tokens (not the input)
        new_tokens = outputs[0][input_length:]
        response = self._tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()
        
        elapsed = time.time() - start_time
        
        # Update stats
        num_new_tokens = len(new_tokens)
        self._total_generations += 1
        self._total_tokens_generated += num_new_tokens
        
        tokens_per_sec = num_new_tokens / max(elapsed, 0.001)
        print(f"   🦙 Generated {num_new_tokens} tokens in {elapsed:.1f}s ({tokens_per_sec:.1f} tok/s)")
        
        return response
    
    # ── High-Level Generation Methods ──────────────────────────
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> str:
        """
        Generate text from a simple prompt.
        
        Args:
            prompt: The input prompt/question.
            max_new_tokens: Override default max tokens.
            temperature: Override default temperature.
            system_prompt: Optional system message.
            
        Returns:
            Generated text response.
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        return self.chat(
            messages=messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            **kwargs,
        )
    
    def generate_with_context(
        self,
        question: str,
        context_chunks: List[str],
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate response using retrieved context (for RAG).
        
        Args:
            question: User's question.
            context_chunks: List of relevant text chunks from vector store.
            system_prompt: Custom system prompt.
            max_new_tokens: Override max tokens.
            
        Returns:
            Generated response based on context.
        """
        # Default RAG system prompt
        if system_prompt is None:
            system_prompt = (
                "You are a helpful AI assistant. Answer the user's question "
                "based ONLY on the provided context. If the context doesn't "
                "contain the answer, say so honestly. Be concise and direct."
            )
        
        # Build context string (simple, clean format)
        context_str = "\n\n".join(context_chunks)
        
        # Build user prompt
        user_prompt = f"""Context:
{context_str}

Question: {question}

Answer:"""
        
        # Generate response
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        
        return self.chat(
            messages=messages,
            max_new_tokens=max_new_tokens,
        )
    
    # ── Streaming Generation ───────────────────────────────────
    
    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> Generator[str, None, None]:
        """
        Generate text with streaming (yields tokens as they are generated).
        
        Args:
            prompt: Input prompt.
            system_prompt: Optional system message.
            
        Yields:
            Generated text chunks.
        """
        from transformers import TextIteratorStreamer
        from threading import Thread
        
        # Build messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Apply template
        formatted_prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        # Tokenize
        inputs = self._tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(self._device)
        
        # Setup streamer
        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        
        # Generation kwargs
        gen_kwargs = {
            **inputs,
            "max_new_tokens": kwargs.get("max_new_tokens", self.max_new_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "top_p": self.top_p,
            "do_sample": True,
            "streamer": streamer,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        
        # Run generation in separate thread
        thread = Thread(target=self._model.generate, kwargs=gen_kwargs)
        thread.start()
        
        # Yield tokens as they're generated
        for text in streamer:
            yield text
        
        thread.join()
        self._total_generations += 1
    
    # ── Utility Methods ────────────────────────────────────────
    
    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in a text."""
        return len(self._tokenizer.encode(text))
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        config = self.MODEL_CONFIGS.get(self.model_name, {})
        
        return {
            "model_name": self.model_name,
            "device": self._device,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "max_context_length": config.get("max_context", 2048),
            "quantization": (
                "4-bit" if self.load_in_4bit 
                else "8-bit" if self.load_in_8bit 
                else "none"
            ),
        }
    
    def get_stats(self) -> Dict:
        """Get generation statistics."""
        return {
            "total_generations": self._total_generations,
            "total_tokens_generated": self._total_tokens_generated,
            "model_name": self.model_name,
            "device": self._device,
        }
    
    def update_generation_params(
        self,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
    ):
        """Update default generation parameters."""
        if max_new_tokens is not None:
            self.max_new_tokens = max_new_tokens
        if temperature is not None:
            self.temperature = temperature
        if top_p is not None:
            self.top_p = top_p
        if top_k is not None:
            self.top_k = top_k
        if repetition_penalty is not None:
            self.repetition_penalty = repetition_penalty
        
        print(f"   ⚙️ Updated generation params")
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded and ready."""
        return self._model is not None and self._tokenizer is not None
    
    def __repr__(self):
        return (
            f"LLMManager(model='{self.model_name}', "
            f"device='{self._device}', loaded={self.is_loaded})"
        )