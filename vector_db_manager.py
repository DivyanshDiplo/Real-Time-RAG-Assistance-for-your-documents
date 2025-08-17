import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import json
from typing import List, Dict, Any
import uuid

class VectorDatabaseManager:
    def __init__(self, db_path="./chroma_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection_name = "enhanced_rag_collection"
        
        # Create or get collection
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Enhanced RAG with multi-modal content"}
            )
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def add_document_content(self, content: Dict[str, Any]) -> bool:
        """Add processed document content to vector database"""
        try:
            # Check if document already exists
            file_hash = content['metadata']['file_hash']
            existing_docs = self.collection.get(
                where={"file_hash": file_hash}
            )
            
            if existing_docs['ids']:
                print(f"Document {content['metadata']['filename']} already exists in database")
                return False
            
            documents = []
            metadatas = []
            ids = []
            
            # Process text content
            for text_chunk in content['text_content']:
                combined_text = f"Page {text_chunk['page']}: {text_chunk['text']}"
                documents.append(combined_text)
                metadatas.append({
                    'content_type': 'text',
                    'page': text_chunk['page'],
                    'filename': content['metadata']['filename'],
                    'file_hash': file_hash,
                    'chunk_id': text_chunk['chunk_id']
                })
                ids.append(text_chunk['chunk_id'])
            
            # Process image content
            for img_chunk in content['image_content']:
                # Combine OCR and handwriting text
                combined_text = f"Page {img_chunk['page']} Image: {img_chunk['ocr_text']} {img_chunk['handwriting_text']}".strip()
                
                if combined_text and len(combined_text) > 10:  # Only add if meaningful content
                    documents.append(combined_text)
                    metadatas.append({
                        'content_type': 'image_ocr',
                        'page': img_chunk['page'],
                        'filename': content['metadata']['filename'],
                        'file_hash': file_hash,
                        'image_path': img_chunk['image_path'],
                        'chunk_id': img_chunk['chunk_id']
                    })
                    ids.append(img_chunk['chunk_id'])
            
            if documents:
                # Generate embeddings
                embeddings = self.embedding_model.encode(documents).tolist()
                
                # Add to collection
                self.collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids,
                    embeddings=embeddings
                )
                
                print(f"Added {len(documents)} chunks from {content['metadata']['filename']}")
                return True
            
        except Exception as e:
            print(f"Error adding document to database: {e}")
            return False
    
    def query_database(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Query the vector database"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                include=['documents', 'metadatas', 'distances']
            )
            
            formatted_results = []
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    'content': doc,
                    'metadata': results['metadatas'][0][i],
                    'relevance_score': 1 - results['distances'][0][i]  # Convert distance to similarity
                })
            
            return formatted_results
            
        except Exception as e:
            print(f"Error querying database: {e}")
            return []
    
    def delete_document(self, file_hash: str) -> bool:
        """Delete a document from the database"""
        try:
            existing_docs = self.collection.get(where={"file_hash": file_hash})
            if existing_docs['ids']:
                self.collection.delete(ids=existing_docs['ids'])
                print(f"Deleted document with hash {file_hash}")
                return True
            return False
        except Exception as e:
            print(f"Error deleting document: {e}")
            return False
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        try:
            count = self.collection.count()
            return {
                'total_chunks': count,
                'collection_name': self.collection_name
            }
        except Exception as e:
            print(f"Error getting database stats: {e}")
            return {}
