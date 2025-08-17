import asyncio
import json
import os
import websockets
import google.generativeai as genai
import base64
import io

# Import our enhanced components
from document_processor import EnhancedDocumentProcessor
from vector_db_manager import VectorDatabaseManager

# Load API key from environment
gemini_api_key = os.environ.get('GOOGLE_API_KEY')
if not gemini_api_key:
    raise RuntimeError("GOOGLE_API_KEY variable not set")

# Configure Gemini
genai.configure(api_key=gemini_api_key)

# Set up the model configuration
generation_config = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 40,
    "max_output_tokens": 2048,
}

# Initialize Gemini client
client = genai.GenerativeModel("gemini-pro")

# Initialize enhanced components
document_processor = EnhancedDocumentProcessor()
vector_db = VectorDatabaseManager()

def query_docs(query: str) -> str:
    """Enhanced query function using vector database"""
    try:
        results = vector_db.query_database(query, n_results=5)
        
        if not results:
            return "No relevant information found in the documents."
        
        # Format response with context
        response_parts = ["Based on the document content:\n"]
        
        for i, result in enumerate(results[:3], 1):  # Limit to top 3 results
            content_type = result['metadata'].get('content_type', 'text')
            page = result['metadata'].get('page', 'Unknown')
            filename = result['metadata'].get('filename', 'Unknown')
            
            response_parts.append(
                f"{i}. From {filename} (Page {page}, {content_type}):\n{result['content']}\n"
            )
        
        return "\n".join(response_parts)
        
    except Exception as e:
        print(f"Error in query_docs: {e}")
        return f"Error processing query: {str(e)}"

# Define the enhanced tool
tool_query_docs = {
    "function_declarations": [
        {
            "name": "query_docs",
            "description": "Query the enhanced document database that includes text, images, and handwritten content.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "query": {
                        "type": "STRING",
                        "description": "The query string to search across all document content including OCR text from images."
                    }
                },
                "required": ["query"]
            }
        }
    ]
}

async def process_uploaded_pdf(file_path: str, filename: str, client_websocket) -> bool:
    """Process uploaded PDF with enhanced extraction"""
    try:
        print(f"Starting PDF processing for: {filename}")
        
        # Extract content from PDF
        await client_websocket.send(json.dumps({
            "text": f"Processing {filename}... Extracting text and images..."
        }))
        
        print(f"Extracting content from: {file_path}")
        content = document_processor.extract_content_from_pdf(file_path)
        print(f"Extraction complete. Text chunks: {len(content['text_content'])}, Image chunks: {len(content['image_content'])}")
        
        # Add to vector database
        await client_websocket.send(json.dumps({
            "text": f"Indexing content from {filename}..."
        }))
        
        print(f"Adding to vector database...")
        success = vector_db.add_document_content(content)
        print(f"Database addition result: {success}")
        
        if success:
            stats = vector_db.get_database_stats()
            return_message = (
                f"✅ Successfully processed {filename}!\n"
                f"📄 Extracted content from {content['metadata']['page_count']} pages\n"
                f"📝 Text chunks: {len(content['text_content'])}\n"
                f"🖼️ Image chunks: {len(content['image_content'])}\n"
                f"📊 Total database chunks: {stats.get('total_chunks', 'Unknown')}"
            )
        else:
            return_message = f"⚠️ {filename} was already in the database or failed to process."
        
        await client_websocket.send(json.dumps({"text": return_message}))
        return success
        
    except Exception as e:
        print(f"Error in process_uploaded_pdf: {e}")
        import traceback
        traceback.print_exc()
        error_message = f"❌ Error processing {filename}: {str(e)}"
        await client_websocket.send(json.dumps({"text": error_message}))
        return False


async def gemini_session_handler(client_websocket: websockets.WebSocketServerProtocol):
    """Enhanced session handler"""
    try:
        print("New client connected")
        config_message = await client_websocket.recv()
        config_data = json.loads(config_message)
        print("Received initial config:", config_data)
        
        # Create downloads directory if it doesn't exist
        os.makedirs("downloads", exist_ok=True)
        
        while True:  # Keep the session alive
            try:
                message = await client_websocket.recv()
                data = json.loads(message)
                
                if "pdf_upload" in data:
                    try:
                        # Handle PDF upload
                        filename = data["pdf_upload"]["filename"]
                        print(f"Receiving PDF: {filename}")
                        
                        file_path = os.path.join("downloads", filename)
                        with open(file_path, "wb") as f:
                            pdf_data = base64.b64decode(data["pdf_upload"]["data"])
                            f.write(pdf_data)
                        print(f"Saved PDF to {file_path}")
                        
                        await process_uploaded_pdf(file_path, filename, client_websocket)
                    except Exception as e:
                        print(f"Error processing PDF upload: {e}")
                        await client_websocket.send(json.dumps({
                            "text": f"Error processing PDF: {str(e)}"
                        }))
                
                elif "realtime_input" in data:
                    # Check if it's a PDF upload or text query
                    if "media_chunks" in data["realtime_input"]:
                        # Handle PDF upload
                        for chunk in data["realtime_input"]["media_chunks"]:
                            if chunk["mime_type"] == "application/pdf":
                                try:
                                    filename = chunk.get("filename", "uploaded.pdf")
                                    print(f"Receiving PDF: {filename}")
                                    
                                    file_path = os.path.join("downloads", filename)
                                    with open(file_path, "wb") as f:
                                        pdf_data = base64.b64decode(chunk["data"])
                                        f.write(pdf_data)
                                    
                                    print(f"Saved PDF to {file_path}")
                                    await process_uploaded_pdf(file_path, filename, client_websocket)
                                    
                                except Exception as e:
                                    print(f"Error processing PDF upload: {e}")
                                    await client_websocket.send(json.dumps({
                                        "text": f"Error processing PDF: {str(e)}"
                                    }))
                    
                    elif "text" in data["realtime_input"]:
                        # Handle text query
                        query_text = data["realtime_input"]["text"]
                        context = query_docs(query_text)
                        prompt = f"Context from documents:\n{context}\n\nQuery: {query_text}\nAnswer:"
                        response = client.generate_content(prompt)
                        await client_websocket.send(json.dumps({"text": response.text}))

                                    
            except websockets.ConnectionClosed:
                print("WebSocket connection closed by client")
                break
            except Exception as e:
                print(f"Error processing message: {e}")
                await client_websocket.send(json.dumps({
                    "text": f"Error: {str(e)}"
                }))
                
    except Exception as e:
        print(f"Error in enhanced Gemini session: {e}")

async def main() -> None:
    async with websockets.serve(gemini_session_handler, "localhost", 9084):
        print("🚀 Enhanced RAG Assistant running on localhost:9084")
        print("📚 Features: Text extraction, Image OCR, Handwriting recognition, Persistent database")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
