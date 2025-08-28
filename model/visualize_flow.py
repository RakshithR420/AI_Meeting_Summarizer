from graphviz import Digraph
from llama_loader import load_llm

llm = load_llm()

def define_pairs(text):
    """
    Converts the text into relationship pairs that teh parse_pairs function can use.
    """
    prompt = f"""
    Extract the key sequential or cause-effect relationships from the following text if it exists
    and express them strictly in the format 'Entity1 -> Entity2', one per line. Do not return the orignal line 'Entity1 -> Entity2'
    If no relationships exist, return an empty string.
    Text:
    {text}
    """

    response = llm(prompt=prompt, max_tokens=200)
    return response['choices'][0]['text'].strip()


def parse_pairs(text):
    """
    Takes input text in the format: A->B and returns a list of tuples (A, B).
    """
    pairs = []
    
    for line in text.strip().split('\n'):
        if '->' in line:
            A, B = [x.strip() for x in line.split('->',1)]
            pairs.append((A, B))
    return pairs
    
def create_flowchart(pairs, output_file = 'flowchart'):
    """
    Creates a flowchart from a list of (A, B) pairs and saves it to output_file.
    """
    dot = Digraph()

    for A, B in pairs:
        dot.edge(A, B)
    dot.render(output_file, format='png', view=True)