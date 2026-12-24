import hashlib
import json
import os
import re
from datetime import datetime
from typing import Dict, List

import docx
import numpy as np
import PyPDF2
from sentence_transformers import SentenceTransformer


class DocumentIngestor:
    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.chunk_size = 300
        self.chunk_overlap = 50

    def parse_document(self, file_path: str) -> Dict:
        file_ext = os.path.splitext(file_path)[1].lower()
        if file_ext == ".pdf":
            return self._parse_pdf(file_path)
        if file_ext == ".docx":
            return self._parse_docx(file_path)
        if file_ext == ".txt":
            return self._parse_txt(file_path)
        if file_ext == ".json":
            return self._parse_json(file_path)
        raise ValueError(f"Unsupported file format: {file_ext}")

    def _parse_pdf(self, file_path: str) -> Dict:
        text = ""
        metadata = {}
        with open(file_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            metadata = {
                "pages": len(reader.pages),
                "title": (
                    reader.metadata.get("/Title", "")
                    if reader.metadata
                    else ""
                ),
                "author": (
                    reader.metadata.get("/Author", "")
                    if reader.metadata
                    else ""
                ),
            }
            for page in reader.pages:
                text += page.extract_text() or ""
        return {"text": text, "metadata": metadata, "file_type": "pdf"}

    def _parse_docx(self, file_path: str) -> Dict:
        document = docx.Document(file_path)
        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )
        return {
            "text": text,
            "metadata": {
                "title": document.core_properties.title,
                "author": document.core_properties.author,
            },
            "file_type": "docx",
        }

    def _parse_txt(self, file_path: str) -> Dict:
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()
        return {"text": text, "metadata": {}, "file_type": "txt"}

    def _parse_json(self, file_path: str) -> Dict:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        text = data.get("text", json.dumps(data))
        return {
            "text": text,
            "metadata": data.get("metadata", {}),
            "file_type": "json",
        }

    def chunk_document(self, text: str, metadata: Dict) -> List[Dict]:
        sentences = [sentence for sentence in text.split(". ") if sentence]
        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_tokens = len(sentence.split())
            if (
                current_chunk
                and current_length + sentence_tokens > self.chunk_size
            ):
                chunk_text = ". ".join(current_chunk)
                if not chunk_text.endswith("."):
                    chunk_text += "."
                chunks.append(
                    {
                        "text": chunk_text,
                        "chunk_index": len(chunks),
                        "token_count": current_length,
                    }
                )

                overlap_words = []
                overlap_length = 0
                for sentence_in_chunk in reversed(current_chunk):
                    words = sentence_in_chunk.split()
                    overlap_words = words + overlap_words
                    overlap_length += len(words)
                    if overlap_length >= self.chunk_overlap:
                        break
                overlap_text = " ".join(overlap_words[-self.chunk_overlap:])
                current_chunk = (
                    [overlap_text, sentence]
                    if overlap_text
                    else [sentence]
                )
                current_length = sum(
                    len(chunk_sentence.split())
                    for chunk_sentence in current_chunk
                )
            else:
                current_chunk.append(sentence)
                current_length += sentence_tokens

        if current_chunk:
            chunk_text = ". ".join(current_chunk)
            if not chunk_text.endswith("."):
                chunk_text += "."
            chunks.append(
                {
                    "text": chunk_text,
                    "chunk_index": len(chunks),
                    "token_count": current_length,
                }
            )

        for chunk in chunks:
            chunk["metadata"] = metadata.copy()
            chunk["chunk_id"] = hashlib.md5(
                chunk["text"].encode()
            ).hexdigest()
        return chunks

    def generate_embeddings(self, chunks: List[Dict]) -> List[Dict]:
        texts = [chunk["text"] for chunk in chunks]
        if not texts:
            return chunks
        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
        )
        for i, chunk in enumerate(chunks):
            chunk["embedding"] = embeddings[i].tolist()
        return chunks

    def extract_metadata(self, text: str, file_metadata: Dict) -> Dict:
        text_lower = text.lower()
        return {
            "document_id": hashlib.md5(text.encode()).hexdigest(),
            "title": file_metadata.get("title", ""),
            "author": file_metadata.get("author", ""),
            "ingestion_date": datetime.now().isoformat(),
            "jurisdiction": self._detect_jurisdiction(text_lower),
            "document_type": self._detect_document_type(text_lower),
            "legal_domain": self._detect_legal_domain(text_lower),
            "year": self._extract_year(text),
            "citations": self._extract_citations(text),
        }

    def _detect_jurisdiction(self, text: str) -> str:
        jurisdictions = {
            "India": ["india", "indian", "ipc", "crpc", "supreme court of india"],
            "USA": ["usa", "united states", "federal", "us code"],
            "UK": ["uk", "united kingdom", "england", "british"],
        }
        for jurisdiction, keywords in jurisdictions.items():
            if any(keyword in text for keyword in keywords):
                return jurisdiction
        return "unknown"

    def _detect_document_type(self, text: str) -> str:
        if "act" in text or "code" in text or "statute" in text:
            return "statute"
        if "v." in text or "versus" in text or "judgment" in text:
            return "case_law"
        if "rule" in text or "regulation" in text:
            return "regulation"
        return "legal_document"

    def _detect_legal_domain(self, text: str) -> str:
        domains = {
            "criminal": ["murder", "theft", "robbery", "crime", "offense"],
            "family": ["divorce", "marriage", "custody", "adoption"],
            "contract": ["contract", "agreement", "breach", "terms"],
            "property": ["property", "land", "lease", "title"],
            "constitutional": [
                "constitution",
                "fundamental rights",
                "article",
            ],
        }
        for domain, keywords in domains.items():
            if any(keyword in text for keyword in keywords):
                return domain
        return "general"

    def _extract_year(self, text: str) -> int:
        year_match = re.search(r"\b(19|20)\d{2}\b", text)
        return int(year_match.group(0)) if year_match else datetime.now().year

    def _extract_citations(self, text: str) -> List[str]:
        citations = []
        statute_pattern = re.compile(r"([A-Za-z\s]+)\s+Act\s+(\d{4})")
        for match in statute_pattern.finditer(text):
            citations.append(f"{match.group(1)}Act, {match.group(2)}")
        case_pattern = re.compile(
            r"([A-Z][a-z]+\s+v\.\s+[A-Z][a-z]+)\s+\((\d{4})\)"
        )
        for match in case_pattern.finditer(text):
            citations.append(f"{match.group(1)} ({match.group(2)})")
        return citations

    def ingest_document(self, file_path: str) -> Dict:
        parsed = self.parse_document(file_path)
        metadata = self.extract_metadata(
            parsed["text"],
            parsed["metadata"],
        )
        chunks = self.chunk_document(parsed["text"], metadata)
        chunks_with_embeddings = self.generate_embeddings(chunks)
        return {
            "document_id": metadata["document_id"],
            "metadata": metadata,
            "chunks": chunks_with_embeddings,
            "total_chunks": len(chunks_with_embeddings),
        }
