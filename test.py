# Test script to verify all imports work
try:
    from document_processor import EnhancedDocumentProcessor
    from vector_db_manager import VectorDatabaseManager
    print("✅ All imports successful!")
except ImportError as e:
    print(f"❌ Import error: {e}")