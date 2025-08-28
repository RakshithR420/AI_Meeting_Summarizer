from llama_cpp import Llama

def load_llm():
    
    return  Llama(
    model_path="C:/Users/raksh/Desktop/AI_Meeting_Summarizer/model/llama-2-7b-chat.Q4_K_M.gguf", 
    n_ctx=4096,  # Increased context window
    n_threads=8,  
    n_batch=512
)