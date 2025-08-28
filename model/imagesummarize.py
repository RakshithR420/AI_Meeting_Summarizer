# model/imagesummarize.py
import os
import re
from typing import List, Tuple, Dict, Any
from collections import defaultdict

from PIL import Image
import cv2
import pytesseract
import spacy
from graphviz import Digraph
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

# --- NOTE: set tesseract cmd path if needed on your machine ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Load spaCy once
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    # If not downloaded yet, raise an informative error
    raise RuntimeError("spacy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm")

# ----------------- Utility / OCR / preprocessing -----------------
def extract_text_from_image_cv2(image_path: str) -> str:
    print("called extract_text_from_image_cv2")
    image = cv2.imread(image_path)
    if image is None:
        return ""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    custom_config = r'--oem 3 --psm 6'
    text = pytesseract.image_to_string(thresh, config=custom_config, lang='eng')
    return text.strip()

def preprocess_text(text: str) -> str:
    text = re.sub(r'^Slide\s+\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^([a-zA-Z¢])\s' , r'• ', text , flags=re.MULTILINE)
    text = re.sub(r'[\*•]', '•', text)
    text = re.sub(r'[“”]', '"', text)
    text = re.sub(r'[‘’]', "'", text)
    text = re.sub(r'—', ' - ', text)
    text = re.sub(r'\s+([.,:;])', r'\1', text)
    text = re.sub(r'([.,:;])([^\s])', r'\1 \2', text)
    text = re.sub(r'(\w)-\s+(\w)', r'\1\2', text)
    text = re.sub(r'[^\S\n]+', ' ', text)
    text = re.sub(r'\n\s+\n', '\n\n', text)
    text = re.sub(r'[^\S\n]+$', '', text, flags=re.MULTILINE)
    return text.strip()

def extract_bullet_points(text: str, bullet_chars='•*-') -> List:
    points = []
    current_level = []
    prev_indent = 0
    for line in text.split('\n'):
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        stripped_line = line.lstrip()
        if any(stripped_line.startswith(char) for char in bullet_chars):
            point = stripped_line[1:].strip()
            if indent > prev_indent:
                current_level.append([point])
            elif indent == prev_indent:
                current_level.append([point])
            else:
                while current_level and indent < prev_indent:
                    last = current_level.pop()
                    if current_level:
                        current_level[-1].append(last)
                    else:
                        points.append(last)
                    prev_indent -= 2
                current_level.append([point])
            prev_indent = indent
    while current_level:
        last = current_level.pop()
        if current_level:
            current_level[-1].append(last)
        else:
            points.append(last)
    return points

# ----------------- Flowchart generation -----------------
def bullet_points_to_flowchart(bullets, output_file_base: str, title="Main Topic") -> str:
    """
    bullets: nested list returned from extract_bullet_points
    output_file_base: full path without extension (e.g. '/abs/path/slide_1_flowchart')
    returns: path to generated PNG
    """
    dot = Digraph(comment="Bullet Points Flowchart")
    dot.attr(rankdir='TB')
    dot.attr('graph', splines='ortho', nodesep='0.5', ranksep='0.7', fontname='Arial')
    dot.attr('node', shape='box', style='rounded', fontname='Arial', margin='0.2', height='0.5')
    dot.attr('edge', color='#666666', penwidth='1.0')
    dot.node('title', title, shape='ellipse', style='filled', fillcolor='lightblue', fontsize='16')

    def add_nodes(items, parent_id, level=0):
        for i, item in enumerate(items):
            if isinstance(item, list) and item:
                node_text = item[0] if isinstance(item[0], str) else str(item[0])
                node_id = f"node_{level}_{i}"
                if len(node_text) > 50:
                    node_text = node_text[:47] + "..."
                fillcolor = '#E8F0FE' if level == 0 else '#F8F9FA'
                # reduce fontsize at deeper levels but keep >=8
                fontsize = max(8, 14 - level)
                dot.node(node_id, node_text, fillcolor=fillcolor, style='filled', fontsize=str(fontsize))
                dot.edge(parent_id, node_id)
                children = [x for x in item[1:] if isinstance(x, list)]
                if children:
                    add_nodes(children, node_id, level + 1)

    add_nodes(bullets, 'title')

    try:
        out_dir = os.path.dirname(output_file_base)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        rendered = dot.render(output_file_base, format='png', cleanup=True)
        png_path = f"{output_file_base}.png"
        return png_path
    except Exception as e:
        print(f"[flowchart] Error generating flowchart for {output_file_base}: {e}")
        return ""

# ----------------- Wordcloud -----------------
def generate_wordcloud(text: str, output_path: str) -> bool:
    presentation_stopwords = {'slide', 'slides', 'presentation', 'overview', 'agenda', 'thank', 'you', 'thanks', 'questions', 'next', 'previous', 'click', 'page'}
    stopwords = set(STOPWORDS).union(presentation_stopwords)
    try:
        wordcloud = WordCloud(width=1200, height=800, background_color='white', stopwords=stopwords, min_font_size=10, max_font_size=120, max_words=100).generate(text)
        out_dir = os.path.dirname(output_path)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        plt.figure(figsize=(15, 8))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close()
        return True
    except Exception as e:
        print(f"[wordcloud] Error: {e}")
        return False

# ----------------- NER helpers -----------------
def extract_named_entities(text: str, slide_id: str) -> List[Tuple[str, str, str]]:
    relevant_labels = {'PERSON', 'ORG', 'GPE', 'PRODUCT', 'DATE'}
    text_clean = re.sub(r'[•\-*]', '', text)
    text_clean = re.sub(r'\s+', ' ', text_clean)
    doc = nlp(text_clean)
    entities = []
    for ent in doc.ents:
        if ent.label_ not in relevant_labels:
            continue
        if len(ent.text.strip()) < 3:
            continue
        entities.append((ent.text.strip(), ent.label_, slide_id))
    return entities

def consolidate_entities(entities: List[Tuple[str, str, str]]):
    entity_dict = defaultdict(lambda: {'label': '', 'count': 0, 'slides': set(), 'variations': set()})
    for text, label, slide in entities:
        canonical = text.lower()
        entity_dict[canonical]['label'] = label
        entity_dict[canonical]['count'] += 1
        entity_dict[canonical]['slides'].add(slide)
        entity_dict[canonical]['variations'].add(text)
    return entity_dict

def save_ner_table(entities: List[Tuple[str, str, str]], output_path: str):
    entity_dict = consolidate_entities(entities)
    rows = []
    for canonical, data in entity_dict.items():
        main_variation = max(data['variations'], key=len)
        rows.append({'Entity': main_variation, 'Type': data['label'], 'Frequency': data['count'], 'Slides': ', '.join(sorted(data['slides'])), 'Variations': ', '.join(sorted(data['variations'], key=len))})
    df = pd.DataFrame(rows)
    if not os.path.exists(os.path.dirname(output_path)) and os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path

def create_ner_graph(entities: List[Tuple[str, str, str]], output_path: str):
    G = nx.Graph()
    entity_dict = consolidate_entities(entities)
    frequent_entities = {k: v for k, v in entity_dict.items() if v['count'] >= 1}
    for canonical, data in frequent_entities.items():
        main_variation = max(data['variations'], key=len)
        G.add_node(main_variation, label=data['label'], size=max(100, data['count']*100), slides=len(data['slides']))
    slide_entities = defaultdict(set)
    for text, _, slide in entities:
        canonical = text.lower()
        if canonical in frequent_entities:
            slide_entities[slide].add(canonical)
    for slide, ents in slide_entities.items():
        ents = list(ents)
        for i in range(len(ents)):
            for j in range(i+1, len(ents)):
                node1 = max(entity_dict[ents[i]]['variations'], key=len)
                node2 = max(entity_dict[ents[j]]['variations'], key=len)
                if G.has_edge(node1, node2):
                    G[node1][node2]['weight'] += 1
                else:
                    G.add_edge(node1, node2, weight=1)
    # Draw graph
    if not os.path.exists(os.path.dirname(output_path)) and os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(20, 14))
    pos = nx.spring_layout(G, k=1.5, iterations=50)
    type_colors = {'PERSON': '#ff7f7f', 'ORG': '#7fbf7f', 'GPE': '#7f7fff', 'PRODUCT': '#ffa07f', 'DATE': '#bf7fbf'}
    node_colors = [type_colors.get(G.nodes[n]['label'], '#cccccc') for n in G.nodes()]
    node_sizes = [G.nodes[n]['size'] for n in G.nodes()]
    edge_weights = [G[u][v]['weight'] for u, v in G.edges()] if G.number_of_edges() > 0 else []
    if edge_weights:
        nx.draw_networkx_edges(G, pos, alpha=0.2, width=[0.5 + min(w, 3) for w in edge_weights])
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, alpha=0.8)
    labels = {}
    for node in G.nodes():
        label = node
        if len(label) > 20:
            words = label.split()
            lines = []
            cur = []
            cur_len = 0
            for w in words:
                if cur_len + len(w) > 20:
                    lines.append(' '.join(cur))
                    cur = [w]
                    cur_len = len(w)
                else:
                    cur.append(w)
                    cur_len += len(w) + 1
            if cur:
                lines.append(' '.join(cur))
            label = '\n'.join(lines)
        labels[node] = label
    for node, label in labels.items():
        x, y = pos[node]
        plt.text(x, y, label, fontsize=10, ha='center', va='center', bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=2.0), wrap=True)
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', label=typ, markerfacecolor=color, markersize=10) for typ, color in type_colors.items()]
    plt.legend(handles=legend_elements, loc='upper right', title="Entity Types", bbox_to_anchor=(1.15, 1))
    plt.title("Named Entity Relationships", pad=12, fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    return output_path

# ----------------- Slide heuristics -----------------
def is_end_slide(text: str) -> bool:
    end_patterns = [r'\b(?:thank|thanks)\s*(?:you|for)\b', r'\bthe\s*end\b', r'\bquestions?\b', r'\bq\s*&\s*a\b', r'\bconclusion\b', r'\bcontacts?\b']
    text_lower = text.lower().strip()
    if any(re.search(pattern, text_lower) for pattern in end_patterns):
        return True
    if len(text_lower.split()) < 10 and any(word in text_lower for word in ['thank', 'end', 'questions']):
        return True
    return False

def has_bullet_content(text: str) -> bool:
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    if not lines:
        return False
    bullet_count = sum(1 for line in lines if line.startswith(('•', '-', '*', '·')))
    has_enough_bullets = bullet_count >= 2
    has_enough_content = len([l for l in lines if len(l) > 10]) >= 2
    not_too_long = all(len(line) < 200 for line in lines)
    return has_enough_bullets and has_enough_content and not_too_long

# ----------------- Main process_presentation -----------------
def process_presentation(image_files: List[str], output_dir: str) -> Dict[str, Any]:
    """
    image_files: list of slide image paths (absolute or relative)
    output_dir: base directory where results will be stored (should be unique per request)
    returns: dict with keys { wordcloud, ner_graph, ner_table, flowcharts, text_content }
    All returned paths are absolute (so app.send_file can serve them).
    """
    # prepare output dirs
    diagrams_dir = os.path.join(output_dir, "diagrams")
    fc_dir = os.path.join(diagrams_dir, "flowchart")
    wc_dir = os.path.join(diagrams_dir, "wordcloud")
    ner_dir = os.path.join(diagrams_dir, "ner")
    os.makedirs(fc_dir, exist_ok=True)
    os.makedirs(wc_dir, exist_ok=True)
    os.makedirs(ner_dir, exist_ok=True)

    results = {'flowcharts': [], 'wordcloud': '', 'ner_graph': '', 'ner_table': '', 'text_content': []}
    all_entities = []
    all_text = []

    # --- DEBUG: Print incoming image files ---
    print("[process_presentation] Received image files:", image_files)
    valid_image_files = [f for f in image_files if f and os.path.exists(f)]
    if not valid_image_files:
        print("[process_presentation] No valid image files found.")
        return results

    for idx, image_path in enumerate(valid_image_files, start=1):
        try:
            text = extract_text_from_image_cv2(image_path)
            text = preprocess_text(text)
            all_text.append(text)
            results['text_content'].append({'slide': idx, 'text': text})

            # flowchart heuristic
            if not is_end_slide(text) and has_bullet_content(text):
                bullets = extract_bullet_points(text)
                if bullets:
                    base_name = os.path.join(fc_dir, f"slide_{idx}_flowchart")
                    png_path = bullet_points_to_flowchart(bullets, base_name, title=f"Slide {idx}")
                    if png_path and os.path.exists(png_path):
                        results['flowcharts'].append(os.path.abspath(png_path))
                    else:
                        print(f"[process_presentation] Flowchart not created for slide {idx}")
            # NER collect
            slide_entities = extract_named_entities(text, str(idx))
            all_entities.extend(slide_entities)
        except Exception as e:
            print(f"[process_presentation] error on slide {idx}: {e}")

    combined_text = "\n".join(all_text) if all_text else " "

    # wordcloud
    wc_path = os.path.join(wc_dir, "presentation_wordcloud.png")
    if generate_wordcloud(combined_text, wc_path) and os.path.exists(wc_path):
        results['wordcloud'] = os.path.abspath(wc_path)
    else:
        print("[process_presentation] Wordcloud not created.")

    # ner table + graph
    ner_table_path = os.path.join(output_dir, "enhanced_ner_entities.csv")
    if all_entities:
        save_ner_table(all_entities, ner_table_path)
        results['ner_table'] = os.path.abspath(ner_table_path)
        ner_graph_path = os.path.join(ner_dir, "enhanced_ner_graph.png")
        create_ner_graph(all_entities, ner_graph_path)
        if os.path.exists(ner_graph_path):
            results['ner_graph'] = os.path.abspath(ner_graph_path)
        else:
            print("[process_presentation] NER graph not created.")
    else:
        # still create an empty CSV for consistency
        pd.DataFrame(columns=['Entity', 'Type', 'Frequency', 'Slides', 'Variations']).to_csv(ner_table_path, index=False)
        results['ner_table'] = os.path.abspath(ner_table_path)

    print("[process_presentation] Results:", results)
    return results
#     frequent_entities = {
#         canonical: data for canonical, data in entity_dict.items()
#         if data['count'] >= min_freq
#     }
    
#     # Add nodes with properties
#     for canonical, data in frequent_entities.items():
#         main_variation = max(data['variations'], key=len)
#         G.add_node(main_variation, 
#                 label=data['label'],
#                 size=data['count']*100,  # Increased size multiplier
#                 slides=len(data['slides']))
    
#     # Add edges with simpler weighting
#     slide_entities = defaultdict(set)
#     for text, _, slide in entities:
#         canonical = text.lower()
#         if canonical in frequent_entities:
#             slide_entities[slide].add(canonical)
    
#     for slide, ents in slide_entities.items():
#         ents = list(ents)
#         for i in range(len(ents)):
#             for j in range(i+1, len(ents)):
#                 node1 = max(entity_dict[ents[i]]['variations'], key=len)
#                 node2 = max(entity_dict[ents[j]]['variations'], key=len)
                
#                 if G.has_edge(node1, node2):
#                     G[node1][node2]['weight'] += 1
#                 else:
#                     G.add_edge(node1, node2, weight=1)
    
#     # Draw the graph
#     plt.figure(figsize=(24, 18))  # Larger figure size
#     pos = nx.spring_layout(G, k=1.5, iterations=50)  # More spread out layout
    
#     # Simplified color scheme
#     type_colors = {
#         'PERSON': '#ff7f7f',  # Softer red
#         'ORG': '#7fbf7f',     # Softer green
#         'GPE': '#7f7fff',     # Softer blue
#         'PRODUCT': '#ffa07f',  # Soft orange
#         'DATE': '#bf7fbf',    # Soft purple
#     }
    
#     node_colors = [type_colors.get(G.nodes[n]['label'], '#cccccc') for n in G.nodes()]
#     node_sizes = [G.nodes[n]['size'] for n in G.nodes()]
    
#     # Draw edges with less emphasis
#     edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
#     nx.draw_networkx_edges(G, pos, 
#                         alpha=0.2,
#                         width=[0.5 + min(w, 3) for w in edge_weights])
    
#     # Draw nodes
#     nx.draw_networkx_nodes(G, pos, 
#                         node_size=node_sizes,
#                         node_color=node_colors,
#                         alpha=0.7)
    
#     # Draw labels with better visibility
#     labels = {}
#     for node, (x, y) in pos.items():
#         # Wrap long text to multiple lines
#         if len(node) > 20:
#             words = node.split()
#             lines = []
#             current_line = []
#             current_length = 0
            
#             for word in words:
#                 if current_length + len(word) > 20:
#                     lines.append(' '.join(current_line))
#                     current_line = [word]
#                     current_length = len(word)
#                 else:
#                     current_line.append(word)
#                     current_length += len(word) + 1
                    
#             if current_line:
#                 lines.append(' '.join(current_line))
#             label = '\n'.join(lines)
#         else:
#             label = node
            
#         labels[node] = label
    
#     # Add labels with white background for better readability
#     for node, label in labels.items():
#         x, y = pos[node]
#         plt.text(x, y, label,
#                 fontsize=10,
#                 ha='center',
#                 va='center',
#                 bbox=dict(facecolor='white',
#                          edgecolor='none',
#                          alpha=0.7,
#                          pad=2.0),
#                 wrap=True)
    
#     # Add legend
#     legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
#                                 label=typ, markerfacecolor=color, markersize=10)
#                     for typ, color in type_colors.items()]
    
#     plt.legend(handles=legend_elements, 
#               loc='upper right',
#               title="Entity Types",
#               bbox_to_anchor=(1.15, 1))
    
#     plt.title("Named Entity Relationships", pad=20, fontsize=16)
#     plt.axis('off')
#     plt.tight_layout()
#     plt.savefig(output_path, dpi=300, bbox_inches='tight')
#     plt.close()
#     print(f"NER graph saved to: {output_path}")

# all_entities = []
# idx = 1
# all_text = ""

# def is_end_slide(text: str) -> bool:
#     """Check if the slide appears to be an ending slide"""
#     end_patterns = [
#         r'\b(?:thank|thanks)\s*(?:you|for)\b',
#         r'\bthe\s*end\b',
#         r'\bquestions?\b',
#         r'\bq\s*&\s*a\b',
#         r'\bconclusion\b',
#         r'\bcontacts?\b'
#     ]
    
#     text_lower = text.lower().strip()
#     # Check for end patterns
#     if any(re.search(pattern, text_lower) for pattern in end_patterns):
#         return True
    
#     # Check if it's a very short slide (typical for end slides)
#     if len(text_lower.split()) < 10 and any(word in text_lower for word in ['thank', 'end', 'questions']):
#         return True
        
#     return False

# def has_bullet_content(text: str) -> bool:
#     """Check if the text contains valid bullet point content"""
#     lines = [line.strip() for line in text.split('\n') if line.strip()]
#     if not lines:
#         return False
    
#     # Count bullet points and meaningful lines
#     bullet_count = sum(1 for line in lines if line.startswith(('•', '-', '*', '·')))
#     # Check content validity
#     has_enough_bullets = bullet_count >= 2
#     has_enough_content = len([l for l in lines if len(l) > 10]) >= 2
#     not_too_long = all(len(line) < 200 for line in lines)  # Avoid processing very long paragraphs
    
#     return has_enough_bullets and has_enough_content and not_too_long

# def sanitize_flowchart_text(text: str) -> str:
#     """Clean text for flowchart nodes"""
#     text = re.sub(r'[<>{}|"\'\\]', '', text)
#     return text[:47] + "..." if len(text) > 50 else text

# def process_presentation(image_files):
#     """Process a list of presentation image files and return results"""
#     all_entities = []
#     all_text = ""
#     results = {
#         'flowcharts': [],
#         'wordcloud': '',
#         'ner_graph': '',
#         'ner_table': '',
#         'text_content': []
#     }
    
#     for idx, image_path in enumerate(image_files, 1):
#         try:
#             text = extract_text_from_image_cv2(image_path)
#             text = preprocess_text(text)
#             all_text += text + "\n"
#             results['text_content'].append({
#                 'slide': idx,
#                 'text': text
#             })
            
#             if not is_end_slide(text) and has_bullet_content(text):
#                 bullets = extract_bullet_points(text)
#                 if bullets:
#                     base_name = f"slide_{idx}"
#                     flowchart_path = os.path.join("TestData/diagrams/flowchart", f"{base_name}_flowchart")
#                     bullet_points_to_flowchart(bullets, flowchart_path, title=f"Slide {idx}")
#                     results['flowcharts'].append(f"{flowchart_path}.png")
            
#             slide_entities = extract_named_entities(text, str(idx))
#             all_entities.extend(slide_entities)
            
#         except Exception as e:
#             print(f"Error processing slide {idx}: {str(e)}")
    
#     try:
#         wordcloud_path = "TestData/diagrams/wordcloud/presentation_wordcloud.png"
#         generate_wordcloud(all_text, wordcloud_path)
#         results['wordcloud'] = wordcloud_path
        
#         ner_table_path = "TestData/enhanced_ner_entities.csv"
#         save_ner_table(all_entities, ner_table_path)
#         results['ner_table'] = ner_table_path
        
#         ner_graph_path = "TestData/diagrams/enhanced_ner_graph.png"
#         create_ner_graph(all_entities, ner_graph_path)
#         results['ner_graph'] = ner_graph_path
        
#     except Exception as e:
#         print(f"Error generating visualizations: {str(e)}")
    
#     return results

# model/imagesummarize.py
import os
import re
from typing import List, Tuple, Dict, Any
from collections import defaultdict

from PIL import Image
import cv2
import pytesseract
import spacy
from graphviz import Digraph
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

# --- NOTE: set tesseract cmd path if needed on your machine ---
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Load spaCy once
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    # If not downloaded yet, raise an informative error
    raise RuntimeError("spacy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm")

# ----------------- Utility / OCR / preprocessing -----------------
def extract_text_from_image_cv2(image_path: str) -> str:
    image = cv2.imread(image_path)
    if image is None:
        return ""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    custom_config = r'--oem 3 --psm 6'
    text = pytesseract.image_to_string(thresh, config=custom_config, lang='eng')
    return text.strip()

def preprocess_text(text: str) -> str:
    text = re.sub(r'^([a-zA-Z¢])\s' , r'• ', text , flags=re.MULTILINE)
    text = re.sub(r'[\*•]', '•', text)
    text = re.sub(r'[“”]', '"', text)
    text = re.sub(r'[‘’]', "'", text)
    text = re.sub(r'—', ' - ', text)
    text = re.sub(r'\s+([.,:;])', r'\1', text)
    text = re.sub(r'([.,:;])([^\s])', r'\1 \2', text)
    text = re.sub(r'(\w)-\s+(\w)', r'\1\2', text)
    text = re.sub(r'[^\S\n]+', ' ', text)
    text = re.sub(r'\n\s+\n', '\n\n', text)
    text = re.sub(r'[^\S\n]+$', '', text, flags=re.MULTILINE)
    return text.strip()

def extract_bullet_points(text: str, bullet_chars='•*-') -> List:
    points = []
    current_level = []
    prev_indent = 0
    for line in text.split('\n'):
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        stripped_line = line.lstrip()
        if any(stripped_line.startswith(char) for char in bullet_chars):
            point = stripped_line[1:].strip()
            if indent > prev_indent:
                current_level.append([point])
            elif indent == prev_indent:
                current_level.append([point])
            else:
                while current_level and indent < prev_indent:
                    last = current_level.pop()
                    if current_level:
                        current_level[-1].append(last)
                    else:
                        points.append(last)
                    prev_indent -= 2
                current_level.append([point])
            prev_indent = indent
    while current_level:
        last = current_level.pop()
        if current_level:
            current_level[-1].append(last)
        else:
            points.append(last)
    return points

# ----------------- Flowchart generation -----------------
def bullet_points_to_flowchart(bullets, output_file_base: str, title="Main Topic") -> str:
    """
    bullets: nested list returned from extract_bullet_points
    output_file_base: full path without extension (e.g. '/abs/path/slide_1_flowchart')
    returns: path to generated PNG
    """
    dot = Digraph(comment="Bullet Points Flowchart")
    dot.attr(rankdir='TB')
    dot.attr('graph', splines='ortho', nodesep='0.5', ranksep='0.7', fontname='Arial')
    dot.attr('node', shape='box', style='rounded', fontname='Arial', margin='0.2', height='0.5')
    dot.attr('edge', color='#666666', penwidth='1.0')
    dot.node('title', title, shape='ellipse', style='filled', fillcolor='lightblue', fontsize='16')

    def add_nodes(items, parent_id, level=0):
        for i, item in enumerate(items):
            if isinstance(item, list) and item:
                node_text = item[0] if isinstance(item[0], str) else str(item[0])
                node_id = f"node_{level}_{i}"
                if len(node_text) > 50:
                    node_text = node_text[:47] + "..."
                fillcolor = '#E8F0FE' if level == 0 else '#F8F9FA'
                # reduce fontsize at deeper levels but keep >=8
                fontsize = max(8, 14 - level)
                dot.node(node_id, node_text, fillcolor=fillcolor, style='filled', fontsize=str(fontsize))
                dot.edge(parent_id, node_id)
                children = [x for x in item[1:] if isinstance(x, list)]
                if children:
                    add_nodes(children, node_id, level + 1)

    add_nodes(bullets, 'title')

    try:
        out_dir = os.path.dirname(output_file_base)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        rendered = dot.render(output_file_base, format='png', cleanup=True)
        png_path = f"{output_file_base}.png"
        return png_path
    except Exception as e:
        print(f"[flowchart] Error generating flowchart for {output_file_base}: {e}")
        return ""

# ----------------- Wordcloud -----------------
def generate_wordcloud(text: str, output_path: str) -> bool:
    presentation_stopwords = {'slide', 'slides', 'presentation', 'overview', 'agenda', 'thank', 'you', 'thanks', 'questions', 'next', 'previous', 'click', 'page'}
    stopwords = set(STOPWORDS).union(presentation_stopwords)
    try:
        wordcloud = WordCloud(width=1200, height=800, background_color='white', stopwords=stopwords, min_font_size=10, max_font_size=120, max_words=100).generate(text)
        out_dir = os.path.dirname(output_path)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        plt.figure(figsize=(15, 8))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close()
        return True
    except Exception as e:
        print(f"[wordcloud] Error: {e}")
        return False

# ----------------- NER helpers -----------------
def extract_named_entities(text: str, slide_id: str) -> List[Tuple[str, str, str]]:
    relevant_labels = {'PERSON', 'ORG', 'GPE', 'PRODUCT', 'DATE'}
    text_clean = re.sub(r'[•\-*]', '', text)
    text_clean = re.sub(r'\s+', ' ', text_clean)
    doc = nlp(text_clean)
    entities = []
    for ent in doc.ents:
        if ent.label_ not in relevant_labels:
            continue
        if len(ent.text.strip()) < 3:
            continue
        entities.append((ent.text.strip(), ent.label_, slide_id))
    return entities

def consolidate_entities(entities: List[Tuple[str, str, str]]):
    entity_dict = defaultdict(lambda: {'label': '', 'count': 0, 'slides': set(), 'variations': set()})
    for text, label, slide in entities:
        canonical = text.lower()
        entity_dict[canonical]['label'] = label
        entity_dict[canonical]['count'] += 1
        entity_dict[canonical]['slides'].add(slide)
        entity_dict[canonical]['variations'].add(text)
    return entity_dict

def save_ner_table(entities: List[Tuple[str, str, str]], output_path: str):
    entity_dict = consolidate_entities(entities)
    rows = []
    for canonical, data in entity_dict.items():
        main_variation = max(data['variations'], key=len)
        rows.append({'Entity': main_variation, 'Type': data['label'], 'Frequency': data['count'], 'Slides': ', '.join(sorted(data['slides'])), 'Variations': ', '.join(sorted(data['variations'], key=len))})
    df = pd.DataFrame(rows)
    if not os.path.exists(os.path.dirname(output_path)) and os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path

def create_ner_graph(entities: List[Tuple[str, str, str]], output_path: str):
    G = nx.Graph()
    entity_dict = consolidate_entities(entities)
    frequent_entities = {k: v for k, v in entity_dict.items() if v['count'] >= 1}
    for canonical, data in frequent_entities.items():
        main_variation = max(data['variations'], key=len)
        G.add_node(main_variation, label=data['label'], size=max(100, data['count']*100), slides=len(data['slides']))
    slide_entities = defaultdict(set)
    for text, _, slide in entities:
        canonical = text.lower()
        if canonical in frequent_entities:
            slide_entities[slide].add(canonical)
    for slide, ents in slide_entities.items():
        ents = list(ents)
        for i in range(len(ents)):
            for j in range(i+1, len(ents)):
                node1 = max(entity_dict[ents[i]]['variations'], key=len)
                node2 = max(entity_dict[ents[j]]['variations'], key=len)
                if G.has_edge(node1, node2):
                    G[node1][node2]['weight'] += 1
                else:
                    G.add_edge(node1, node2, weight=1)
    # Draw graph
    if not os.path.exists(os.path.dirname(output_path)) and os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(20, 14))
    pos = nx.spring_layout(G, k=1.5, iterations=50)
    type_colors = {'PERSON': '#ff7f7f', 'ORG': '#7fbf7f', 'GPE': '#7f7fff', 'PRODUCT': '#ffa07f', 'DATE': '#bf7fbf'}
    node_colors = [type_colors.get(G.nodes[n]['label'], '#cccccc') for n in G.nodes()]
    node_sizes = [G.nodes[n]['size'] for n in G.nodes()]
    edge_weights = [G[u][v]['weight'] for u, v in G.edges()] if G.number_of_edges() > 0 else []
    if edge_weights:
        nx.draw_networkx_edges(G, pos, alpha=0.2, width=[0.5 + min(w, 3) for w in edge_weights])
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, alpha=0.8)
    labels = {}
    for node in G.nodes():
        label = node
        if len(label) > 20:
            words = label.split()
            lines = []
            cur = []
            cur_len = 0
            for w in words:
                if cur_len + len(w) > 20:
                    lines.append(' '.join(cur))
                    cur = [w]
                    cur_len = len(w)
                else:
                    cur.append(w)
                    cur_len += len(w) + 1
            if cur:
                lines.append(' '.join(cur))
            label = '\n'.join(lines)
        labels[node] = label
    for node, label in labels.items():
        x, y = pos[node]
        plt.text(x, y, label, fontsize=10, ha='center', va='center', bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=2.0), wrap=True)
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', label=typ, markerfacecolor=color, markersize=10) for typ, color in type_colors.items()]
    plt.legend(handles=legend_elements, loc='upper right', title="Entity Types", bbox_to_anchor=(1.15, 1))
    plt.title("Named Entity Relationships", pad=12, fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    return output_path

# ----------------- Slide heuristics -----------------
def is_end_slide(text: str) -> bool:
    end_patterns = [r'\b(?:thank|thanks)\s*(?:you|for)\b', r'\bthe\s*end\b', r'\bquestions?\b', r'\bq\s*&\s*a\b', r'\bconclusion\b', r'\bcontacts?\b']
    text_lower = text.lower().strip()
    if any(re.search(pattern, text_lower) for pattern in end_patterns):
        return True
    if len(text_lower.split()) < 10 and any(word in text_lower for word in ['thank', 'end', 'questions']):
        return True
    return False

def has_bullet_content(text: str) -> bool:
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    if not lines:
        return False
    bullet_count = sum(1 for line in lines if line.startswith(('•', '-', '*', '·')))
    has_enough_bullets = bullet_count >= 2
    has_enough_content = len([l for l in lines if len(l) > 10]) >= 2
    not_too_long = all(len(line) < 200 for line in lines)
    return has_enough_bullets and has_enough_content and not_too_long

# ----------------- Main process_presentation -----------------
def process_presentation(image_files: List[str], output_dir: str) -> Dict[str, Any]:
    """
    image_files: list of slide image paths (absolute or relative)
    output_dir: base directory where results will be stored (should be unique per request)
    returns: dict with keys { wordcloud, ner_graph, ner_table, flowcharts, text_content }
    All returned paths are absolute (so app.send_file can serve them).
    """
    # prepare output dirs
    diagrams_dir = os.path.join(output_dir, "diagrams")
    fc_dir = os.path.join(diagrams_dir, "flowchart")
    wc_dir = os.path.join(diagrams_dir, "wordcloud")
    ner_dir = os.path.join(diagrams_dir, "ner")
    os.makedirs(fc_dir, exist_ok=True)
    os.makedirs(wc_dir, exist_ok=True)
    os.makedirs(ner_dir, exist_ok=True)

    results = {'flowcharts': [], 'wordcloud': '', 'ner_graph': '', 'ner_table': '', 'text_content': []}
    all_entities = []
    all_text = []

    for idx, image_path in enumerate(image_files, start=1):
        try:
            text = extract_text_from_image_cv2(image_path)
            text = preprocess_text(text)
            all_text.append(text)
            results['text_content'].append({'slide': idx, 'text': text})

            # flowchart heuristic
            if not is_end_slide(text) and has_bullet_content(text):
                bullets = extract_bullet_points(text)
                if bullets:
                    base_name = os.path.join(fc_dir, f"slide_{idx}_flowchart")
                    png_path = bullet_points_to_flowchart(bullets, base_name, title=f"Slide {idx}")
                    if png_path:
                        results['flowcharts'].append(os.path.abspath(png_path))

            # NER collect
            slide_entities = extract_named_entities(text, str(idx))
            all_entities.extend(slide_entities)
        except Exception as e:
            print(f"[process_presentation] error on slide {idx}: {e}")

    combined_text = "\n".join(all_text) if all_text else " "

    # wordcloud
    wc_path = os.path.join(wc_dir, "presentation_wordcloud.png")
    if generate_wordcloud(combined_text, wc_path):
        results['wordcloud'] = os.path.abspath(wc_path)

    # ner table + graph
    ner_table_path = os.path.join(output_dir, "enhanced_ner_entities.csv")
    if all_entities:
        save_ner_table(all_entities, ner_table_path)
        results['ner_table'] = os.path.abspath(ner_table_path)
        ner_graph_path = os.path.join(ner_dir, "enhanced_ner_graph.png")
        create_ner_graph(all_entities, ner_graph_path)
        results['ner_graph'] = os.path.abspath(ner_graph_path)
    else:
        # still create an empty CSV for consistency
        pd.DataFrame(columns=['Entity', 'Type', 'Frequency', 'Slides', 'Variations']).to_csv(ner_table_path, index=False)
        results['ner_table'] = os.path.abspath(ner_table_path)

    return results
