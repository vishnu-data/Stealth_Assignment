from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os

# Import your RAG model functions
try:
    from rag_model import build_model, load_files, create_vector_database, create_qa_retrieval_chain, ask_your_bot
    print("RAG model imported successfully")
except ImportError as e:
    print(f"Error importing RAG model: {e}")

# Create Flask app
app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

# Configure upload settings
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route("/")
def index():
    """Serves the main HTML file"""
    try:
        return app.send_static_file("index.html")
    except Exception as e:
        return jsonify({"error": f"Error serving index.html: {str(e)}"}), 500

@app.route("/load_model", methods=["POST"])
def load_model_endpoint():
    """Load the LLM model"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
            
        model_name = data.get("model_name", "").strip()
        if not model_name:
            model_name = "microsoft/phi-1_5"
            
        print(f"Loading model: {model_name}")
        message = build_model(model_name)
        return jsonify({"message": message})
        
    except Exception as e:
        print(f"Error in load_model_endpoint: {e}")
        return jsonify({"error": f"Error loading model: {str(e)}"}), 500

@app.route("/process_files", methods=["POST"])
def process_files_endpoint():
    """Process uploaded files"""
    try:
        files = request.files.getlist("files")
        if not files or len(files) == 0:
            return jsonify({"error": "No files uploaded"}), 400
            
        print(f"Processing {len(files)} files")
        message = load_files(files)
        return jsonify({"message": message})
        
    except Exception as e:
        print(f"Error in process_files_endpoint: {e}")
        return jsonify({"error": f"Error processing files: {str(e)}"}), 500

@app.route("/create_vector_db", methods=["POST"])
def vector_db_endpoint():
    """Create vector database"""
    try:
        print("Creating vector database")
        message = create_vector_database()
        return jsonify({"message": message})
        
    except Exception as e:
        print(f"Error in vector_db_endpoint: {e}")
        return jsonify({"error": f"Error creating vector database: {str(e)}"}), 500

@app.route("/setup_qa_chain", methods=["POST"])
def qa_chain_endpoint():
    """Setup QA retrieval chain"""
    try:
        print("Setting up QA chain")
        message = create_qa_retrieval_chain()
        return jsonify({"message": message})
        
    except Exception as e:
        print(f"Error in qa_chain_endpoint: {e}")
        return jsonify({"error": f"Error setting up QA chain: {str(e)}"}), 500

@app.route("/query", methods=["POST"])
def query_endpoint():
    """Process user queries"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
            
        question = data.get("question", "").strip()
        if not question:
            return jsonify({"error": "No question provided"}), 400
            
        print(f"Processing query: {question}")
        answer = ask_your_bot(question, [])
        return jsonify({"answer": answer})
        
    except Exception as e:
        print(f"Error in query_endpoint: {e}")
        return jsonify({"error": f"Error processing query: {str(e)}"}), 500

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "message": "Flask app is running"})

@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large. Maximum size is 16MB"}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    print("Starting Flask application...")
    print("Make sure you have:")
    print("1. rag_model.py in the same directory")
    print("2. index.html in the static/ folder")
    print("3. Required packages installed")
    
    app.run(host='0.0.0.0', port=5000, debug=True)