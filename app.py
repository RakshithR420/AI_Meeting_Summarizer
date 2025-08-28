from flask import Flask, request, jsonify, send_file
import os
from flask_cors import CORS
import uuid
from werkzeug.utils import secure_filename
from model.orchestrator import ProcessingOrchestrator
from email_workflow.email_tools import EmailTool
from pptx import Presentation
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
RESULTS_FOLDER = "results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER

ALLOWED_EXTENSIONS = {
    "image": {"jpg", "jpeg", "png"},
    "audio": {"wav", "mp3", "m4a"},
    "video": {"mp4", "mov", "avi"},
    "presentation": {"ppt", "pptx"},
    "any": {"jpg", "jpeg", "png", "wav", "mp3", "m4a", "mp4", "mov", "avi"}
}

def allowed_file(filename, filetype="any"):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS[filetype]

def save_file(file, folder):
    filename = secure_filename(file.filename)
    filepath = os.path.join(folder, filename)
    file.save(filepath)
    return filepath

@app.route('/upload', methods=['POST'])
def upload_files():
    request_id = str(uuid.uuid4())
    upload_dir = os.path.join(app.config['UPLOAD_FOLDER'], request_id)
    os.makedirs(upload_dir, exist_ok=True)
    results_dir = os.path.join(app.config['RESULTS_FOLDER'], request_id)
    os.makedirs(results_dir, exist_ok=True)
    
    files = {'video': None, 'audio': None, 'slides': []}

    if 'audio' in request.files:
        audio_file = request.files['audio']
        if audio_file and allowed_file(audio_file.filename, 'audio'):
            files['audio'] = save_file(audio_file, upload_dir)
    
    if 'video' in request.files:
        video_file = request.files['video']
        if video_file and allowed_file(video_file.filename, 'video'):
            files['video'] = save_file(video_file, upload_dir)
    

    # --- PPT HANDLING ---
    if 'ppt' in request.files:
        ppt_file = request.files["ppt"]
        if ppt_file and allowed_file(ppt_file.filename, 'presentation'):
            ppt_path = save_file(ppt_file, upload_dir)
            files['slides'] = ppt_path
   
    
    orchestrator = ProcessingOrchestrator(output_base=results_dir)
    result = orchestrator.process_content(
        video=files['video'],
        audio=files['audio'],
        slides=files['slides'] if files['slides'] else None
    )    # def rel_path(path):
    #     if path and os.path.exists(path):
    #         return os.path.relpath(path, '.')
    #     return None

    # response = {
    #     "transcript": result.get("transcript"),
    #     "summary": result.get("summary"),
    #     "topic_segments": result.get("topic_segments", []),
    #     "segment_summaries": result.get("segment_summaries", []),
    #     "text_content": result.get("text_content", []),
    #     "extracted_text": result.get("extracted_text", "")
    # }
    # for key in ["wordcloud", "ner_graph"]:
    #     if result.get(key):
    #         response[key] = rel_path(result[key])
    # if result.get("flowcharts"):
    #     response["flowcharts"] = [rel_path(p) for p in result["flowcharts"] if p and os.path.exists(p)]



    return jsonify(result)

@app.route('/transcribe', methods=['POST'])
def transcribe_and_summarize():
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    audio_file = request.files['audio']
    if not audio_file or not allowed_file(audio_file.filename, 'audio'):
        return jsonify({"error": "Invalid audio file"}), 400

    request_id = str(uuid.uuid4())
    upload_dir = os.path.join(app.config['UPLOAD_FOLDER'], request_id)
    os.makedirs(upload_dir, exist_ok=True)
    audio_path = save_file(audio_file, upload_dir)

    orchestrator = ProcessingOrchestrator(output_base=upload_dir)
    result = orchestrator.process_content(audio=audio_path)

    response = {
        "transcript": result.get("transcript"),
        "summary": result.get("summary"),
        "topic_segments": result.get("topic_segments", []),
        "segment_summaries": result.get("segment_summaries", []),
        "extracted_text": result.get("extracted_text", "")
    }

    return jsonify(response)

@app.route('/send_action_items', methods=['POST'])
def send_action_items():
    data = request.get_json()
    action_items = data.get("action_items")
    if not action_items or not isinstance(action_items, dict):
        return jsonify({"error": "No action items provided"}), 400

    email_tool = EmailTool()
    sent = []
    errors = []
    for name, tasks in action_items.items():
        if not tasks:
            continue
        body = f"Hi {name.title()},\n\nYou have the following action items from the meeting:\n"
        for item in tasks:
            body += f"- {item}\n"
        body += "\nRegards,\nYour Team"
        try:
            email_tool.send(name, body)
            sent.append(name)
        except Exception as e:
            errors.append({"name": name, "error": str(e)})

    return jsonify({"sent": sent, "errors": errors})

@app.route('/results/<path:filename>')
def serve_file(filename):
    abs_path = os.path.abspath(filename)
    if not os.path.exists(abs_path):
        return jsonify({"error": "File not found"}), 404
    return send_file(abs_path)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
