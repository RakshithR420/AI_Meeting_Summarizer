# model/summarize.py
import re
from sentence_transformers import SentenceTransformer, util
from nltk.tokenize import sent_tokenize
import nltk
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from .llama_loader import load_llm
import json
nltk.download("punkt")

# Load LLM + models
llm = load_llm()
model = SentenceTransformer("all-mpnet-base-v2")  # all-mpnet-base-v2 is used for embeddings and chunking
transition_markers = [
    "topic", "next", "moving on", "then", "after that", "subsequently",
    "following that", "now onto", "proceeding", "we will now", "in the next section",
    "let's shift", "let's discuss", "let's move", "switching gears", "on another note",
    "turning to", "let's continue", "let's proceed", "the next point", "the next item",
    "let's address", "let's cover", "let's talk about", "let's focus on", "shifting focus",
    "as for", "regarding", "with respect to", "as we move forward", "to continue",
    "moving forward", "let's transition", "let's go to", "let's turn to"
]
marker_embeddings = model.encode(transition_markers, convert_to_tensor=True)
embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-mpnet-base-v2")  # all-mpnet-base-v2 for ChromaDB

def chunk_text_semantically(transcript, similarity_threshold=0.5, max_chunk_sentences=40):
    print("chunk_text_semantically called")
    sentences = sent_tokenize(transcript)
    sentence_embeddings = model.encode(sentences, convert_to_tensor=True)  # batch encoding
    chunks = []
    current_chunk = []

    for sent, sent_embedding in zip(sentences, sentence_embeddings):
        sim_scores = util.cos_sim(sent_embedding, marker_embeddings)
        if sim_scores.max() > similarity_threshold:
            if current_chunk:
                # Split current_chunk further if too large
                while len(current_chunk) > max_chunk_sentences:
                    chunks.append(" ".join(current_chunk[:max_chunk_sentences]))
                    current_chunk = current_chunk[max_chunk_sentences:]
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                current_chunk = []
        current_chunk.append(sent)

    if current_chunk:
        while len(current_chunk) > max_chunk_sentences:
            chunks.append(" ".join(current_chunk[:max_chunk_sentences]))
            current_chunk = current_chunk[max_chunk_sentences:]
        if current_chunk:
            chunks.append(" ".join(current_chunk))
    print(len(chunks), "chunks created")
    return chunks


def summarize_text_per_segment(chunks: list[str]):
    all_headings = []
    all_action_items = []
    all_summaries = []

    for idx, chunk_text in enumerate(chunks, start=1):
        # Heading
        prompt_heading = f"""
        You are a meeting summarizer. For the following text, provide only a concise heading. Do not include anything else.

        Text:
        {chunk_text}

        Heading:
        """
        try:
            output_heading = llm(prompt_heading, max_tokens=32, stop=["\n", "</s>"])
            heading = output_heading.get('choices')[0].get('text', '').strip()
        except Exception as e:
            print(f"Error getting heading for chunk {idx}: {str(e)}")
            heading = ""

        # Summary
        prompt_summary = f"""
        You are a meeting summarizer. For the following text, provide only a summary. Do not include anything else.

        Text:   
        {chunk_text}

        Summary:
        """
        try:
            output_summary = llm(prompt_summary, max_tokens=256, stop=["\n", "</s>"])
            summary = output_summary.get('choices')[0].get('text', '').strip()
        except Exception as e:
            print(f"Error getting summary for chunk {idx}: {str(e)}")
            summary = ""

        # Action Items
        prompt_action = f"""
        You are a meeting summarizer. For the following text, list all individualized action items with the name of the individual. Do not include anything else.

        Text:
        {chunk_text}

        Action Items:
        """
        try:
            output_action = llm(prompt_action, max_tokens=128, stop=["</s>"])
            action_items_text = output_action.get('choices')[0].get('text', '').strip()
            if action_items_text.lower() == "none":
                items = []
            else:
                items = [item.strip('-• ').strip() for item in action_items_text.split('\n') if item.strip()]
        except Exception as e:
            print(f"Error getting action items for chunk {idx}: {str(e)}")
            items = []

        all_headings.append(heading)
        all_summaries.append(summary)
        all_action_items.extend(items)

    return {
        "headings": all_headings,
        "action_items": all_action_items,
        "summaries": all_summaries
    }


def summarize_text(transcript: str) -> str:
    if not transcript or len(transcript.strip()) == 0:
        print("Empty transcript provided")
        return None
        
    try:
        client = chromadb.PersistentClient(path="./chroma_db")
        
        # Store meeting chunks
        collection = client.get_or_create_collection(
            name="meeting_chunks",
            embedding_function=embedding_function
        )
        
        chunks = chunk_text_semantically(transcript, max_chunk_sentences=40)
        if not chunks:
            return transcript[:500]  # Return truncated original if chunking fails
            
        collection.add(
            documents=chunks,
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            metadatas=[{"index": i} for i in range(len(chunks))]
        )
        
        # Generate summary
        prompt = f"[INST] Summarize this text concisely:\n{transcript[:2000]}[/INST]"
        output = llm(prompt, max_tokens=500, stop=["</s>"])
        summary = output['choices'][0]['text'].strip()
        
        return summary if summary else transcript[:500]
        
    except Exception as e:
        print(f"Summarization error: {str(e)}") 
        return transcript[:500]  # Return truncated original on error
        return transcript[:500]  # Return truncated original on error
