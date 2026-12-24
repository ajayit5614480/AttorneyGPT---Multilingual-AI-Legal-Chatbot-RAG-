# AttorneyGPT - Multilingual AI Legal Chatbot RAG

The core Python modules are in `src/`:

- `query_processor.py` - language detection, preprocessing, entity extraction, and query classification
- `document_retriever.py` - vector indexing and hybrid document ranking
- `response_generator.py` - local or OpenAI response generation
- `document_ingestor.py` - PDF, DOCX, TXT, and JSON document ingestion

Install dependencies with:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```