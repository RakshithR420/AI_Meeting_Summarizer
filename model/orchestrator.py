from .transcribe import transcribe_Text
from .summarize import summarize_text_per_segment, chunk_text_semantically, summarize_text
import os
from .imagesummarize import process_presentation, extract_text_from_image_cv2, preprocess_text, extract_bullet_points, bullet_points_to_flowchart
from .slidecapture import extract_slides
from pdf2image import convert_from_path
from pptx import Presentation
from PIL import Image, ImageDraw
from spire.presentation import *
class ProcessingOrchestrator:
    def __init__(self, output_base="results"):
        self.output_dir = os.path.abspath(output_base)
        os.makedirs(self.output_dir, exist_ok=True)

    def process_content(self, video=None, audio=None, slides=None):
        results = {
            "transcript": None,
            "summary": None,
            "headings": [],
            "action_items": [],
            "topic_segments": [],
            "segment_summaries": [],
            "extracted_text": "",
            "text_content": [],
            "wordcloud": None,
            "ner_graph": None,
            "flowcharts": []
        }
        try:
            # --- VIDEO HANDLING ---
            if video:
                slides_folder = os.path.join(self.output_dir, "extracted_slides")
                os.makedirs(slides_folder, exist_ok=True)
                extract_slides(video, slides_folder)
                # Get all slide image paths
                slide_image_paths = [
                    os.path.join(slides_folder, f)
                    for f in os.listdir(slides_folder)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
                ]
                # Generate flowcharts, wordcloud, ner for extracted slides
                slide_results = process_presentation(slide_image_paths, output_dir=self.output_dir)
                if slide_results:
                    for key in ["wordcloud", "ner_graph"]:
                        results[key] = slide_results.get(key)
                    if slide_results.get("flowcharts"):
                        results["flowcharts"].extend(slide_results["flowcharts"])
                    if slide_results.get("text_content"):
                        results["text_content"].extend(slide_results["text_content"])

            # --- AUDIO HANDLING ---
            if audio:
                transcript = transcribe_Text(audio)
                if transcript:
                    topic_segments = chunk_text_semantically(transcript) or []
                    segment_summaries = summarize_text_per_segment(topic_segments) or []
                    
                    full_summary = summarize_text(transcript)
                    results.update({
                        "transcript": transcript,
                        "summary": full_summary,
                        "topic_segments": topic_segments,
                        "headings": segment_summaries["headings"],
                        "action_items": segment_summaries["action_items"],
                        "segment_summaries": segment_summaries["summaries"],
                        "extracted_text": "",
                        "text_content": [{"type": "audio", "text": transcript, "slide": "Audio Transcript"}]
                    })
                else:
                    results["extracted_text"] = "No transcript could be generated from the audio."           
                print("audio")            
            # --- SLIDES HANDLING --- #
            if slides:
                ppt_slide_dir = os.path.join(self.output_dir, "ppt_slides_individual")
                os.makedirs(ppt_slide_dir, exist_ok=True)

                from spire.presentation import Presentation

                prs = Presentation()
                prs.LoadFromFile(slides)

                slide_image_paths = []

                for idx, slide in enumerate(prs.Slides):
                    image_path = os.path.join(ppt_slide_dir, f"slide_{idx + 1}.png")
                    image_stream = slide.SaveAsImage()
                    image_stream.Save(image_path)
                    image_stream.Close()  # Ensure the image file is closed and written
                    slide_image_paths.append(image_path)

                # Wait for all images to exist before OCR
                import time
                for path in slide_image_paths:
                    while not os.path.exists(path):
                        time.sleep(0.05)

                # --- Implement imagesummarize functions here ---
                all_text = []
                for idx, img_path in enumerate(slide_image_paths, 1):
                    text = extract_text_from_image_cv2(img_path)
                    text = preprocess_text(text)
                    all_text.append(text)
                    results["text_content"].append({"slide": idx, "text": text})

                    # Flowchart
                    if text and len(text) > 0:
                        if not self._is_end_slide(text) and self._has_bullet_content(text):
                            bullets = extract_bullet_points(text)
                            if bullets:
                                base_name = os.path.join(self.output_dir, "diagrams", "flowchart", f"slide_{idx}_flowchart")
                                png_path = bullet_points_to_flowchart(bullets, base_name, title=f"Slide {idx}")
                                if png_path and os.path.exists(png_path):
                                    results["flowcharts"].append(os.path.abspath(png_path))

                # Wordcloud
                combined_text = "\n".join(all_text)
                wc_path = os.path.join(self.output_dir, "diagrams", "wordcloud", "presentation_wordcloud.png")
                from .imagesummarize import generate_wordcloud
                if generate_wordcloud(combined_text, wc_path) and os.path.exists(wc_path):
                    results["wordcloud"] = os.path.abspath(wc_path)

            return results

        except Exception as e:
            import traceback
            print("error")
            print(f"Error: {str(e)}\n{traceback.format_exc()}")
            results["extracted_text"] = f"Error: {str(e)}\n{traceback.format_exc()}"
            return results

    # Helper methods for slide heuristics (copied from imagesummarize)
    def _is_end_slide(self, text):
        import re
        end_patterns = [r'\b(?:thank|thanks)\s*(?:you|for)\b', r'\bthe\s*end\b', r'\bquestions?\b', r'\bq\s*&\s*a\b', r'\bconclusion\b', r'\bcontacts?\b']
        text_lower = text.lower().strip()
        if any(re.search(pattern, text_lower) for pattern in end_patterns):
            return True
        if len(text_lower.split()) < 10 and any(word in text_lower for word in ['thank', 'end', 'questions']):
            return True
        return False

    def _has_bullet_content(self, text):
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        if not lines:
            return False
        bullet_count = sum(1 for line in lines if line.startswith(('•', '-', '*', '·')))
        has_enough_bullets = bullet_count >= 2
        has_enough_content = len([l for l in lines if len(l) > 10]) >= 2
        not_too_long = all(len(line) < 200 for line in lines)
        return has_enough_bullets and has_enough_content and not_too_long