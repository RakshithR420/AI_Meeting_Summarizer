import whisper
import torch
from typing import Optional, Dict

def transcribe_Text(file_path: str) -> Optional[str]:
    try:
        print(f"Starting transcription of {file_path}")
        print(f"Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = whisper.load_model("base").to(device)
        
        print("Model loaded, starting transcription...")
        result = model.transcribe(file_path)
        
        if not result or "text" not in result:
            print("No text was transcribed")
            return None
            
        print(f"Transcription successful, length: {len(result['text'])}")
        return result["text"]
        
    except Exception as e:
        print(f"Transcription error: {str(e)}")
        import traceback
        print(traceback.format_exc())
        return None
