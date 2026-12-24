import re
from typing import Dict, List

import spacy
import torch
from langdetect import detect_langs
from transformers import AutoModel, AutoTokenizer


class QueryProcessor:
    def __init__(self):
        self.supported_languages = {
            "en": "English",
            "hi": "Hindi",
            "ta": "Tamil",
            "bn": "Bengali",
            "te": "Telugu",
            "mr": "Marathi",
            "gu": "Gujarati",
            "kn": "Kannada",
            "ml": "Malayalam",
            "pa": "Punjabi",
        }
        try:
            self.nlp_en = spacy.load("en_core_legal_sm")
        except OSError:
            self.nlp_en = spacy.load("en_core_web_sm")

        self.tokenizer = AutoTokenizer.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.model = AutoModel.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.stop_words = self._load_stop_words()

    def detect_language(self, text: str) -> Dict:
        try:
            predictions = detect_langs(text)
            primary_lang = predictions[0].lang
            confidence = predictions[0].prob
            is_supported = primary_lang in self.supported_languages
            is_mixed = (
                len(predictions) > 1 and predictions[1].prob > 0.3
            )
            return {
                "detected_language": primary_lang,
                "language_name": self.supported_languages.get(primary_lang, "Unknown"),
                "confidence_score": confidence,
                "is_supported": is_supported,
                "is_mixed": is_mixed,
                "secondary_languages": [
                    prediction.lang
                    for prediction in predictions[1:3]
                    if prediction.prob > 0.2
                ],
            }
        except Exception:
            return {
                "detected_language": "en",
                "language_name": "English",
                "confidence_score": 0.5,
                "is_supported": True,
                "is_mixed": False,
                "secondary_languages": [],
            }

    def preprocess_text(self, text: str, language: str = "en") -> str:
        text = text.lower()
        text = re.sub(r"[^\w\s§®TM©]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        if language in self.stop_words:
            words = text.split()
            words = [word for word in words if word not in self.stop_words[language]]
            text = " ".join(words)
        return text

    def tokenize(self, text: str, language: str = "en") -> List[str]:
        if language == "en":
            doc = self.nlp_en(text)
            return [token.text for token in doc if not token.is_space]
        return text.split()

    def extract_named_entities(self, text: str) -> Dict:
        doc = self.nlp_en(text)
        entities = {
            "statutes": [],
            "case_laws": [],
            "courts": [],
            "legal_terms": [],
            "dates": [],
            "jurisdictions": [],
        }
        statute_pattern = re.compile(
            r"(section|article|act|code)\s+(\d+)", re.IGNORECASE
        )
        case_pattern = re.compile(
            r"([A-Z][a-z]+\s+v\.\s+[A-Z][a-z]+)", re.IGNORECASE
        )

        for match in statute_pattern.finditer(text):
            entities["statutes"].append(
                {
                    "text": match.group(0),
                    "section": match.group(2),
                    "type": match.group(1).lower(),
                }
            )
        for match in case_pattern.finditer(text):
            entities["case_laws"].append(
                {"text": match.group(0), "citation": match.group(0)}
            )
        for ent in doc.ents:
            if ent.label_ in ["LAW", "ORG"]:
                entities["legal_terms"].append(
                    {"text": ent.text, "label": ent.label_}
                )
            elif ent.label_ in ["DATE", "TIME"]:
                entities["dates"].append({"text": ent.text, "label": ent.label_})
            elif ent.label_ == "GPE":
                entities["jurisdictions"].append(
                    {"text": ent.text, "label": ent.label_}
                )
        return entities

    def classify_intent(self, text: str) -> Dict:
        text_lower = text.lower()
        query_types = {
            "informational": [
                "what",
                "why",
                "explain",
                "describe",
                "meaning",
                "definition",
            ],
            "procedural": ["how to", "procedure", "process", "steps", "file", "apply"],
            "comparative": ["difference", "compare", "versus", "vs", "between"],
            "definitional": ["define", "meaning", "what is", "term"],
            "drafting": ["draft", "prepare", "write", "format", "template"],
        }
        legal_domains = {
            "criminal_law": [
                "murder",
                "theft",
                "robbery",
                "assault",
                "crime",
                "offense",
                "punishment",
                "bail",
            ],
            "family_law": [
                "divorce",
                "marriage",
                "custody",
                "maintenance",
                "adoption",
                "inheritance",
            ],
            "contract_law": [
                "contract",
                "agreement",
                "breach",
                "terms",
                "clause",
                "consideration",
            ],
            "property_law": [
                "property",
                "ownership",
                "land",
                "lease",
                "rent",
                "title",
                "possession",
            ],
            "constitutional_law": [
                "fundamental rights",
                "constitution",
                "article",
                "writ",
                "amendment",
            ],
            "labor_law": [
                "employee",
                "employer",
                "wages",
                "workplace",
                "termination",
                "compensation",
            ],
            "civil_procedure": [
                "suit",
                "plaint",
                "summons",
                "appeal",
                "decree",
                "execution",
            ],
            "tax_law": [
                "tax",
                "income tax",
                "gst",
                "deduction",
                "assessment",
                "return",
            ],
        }

        detected_type = "informational"
        max_score = 0
        for qtype, keywords in query_types.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            if score > max_score:
                max_score = score
                detected_type = qtype

        detected_domain = "general"
        max_score = 0
        for domain, keywords in legal_domains.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            if score > max_score:
                max_score = score
                detected_domain = domain

        urgency = "low"
        urgency_keywords = {
            "high": ["urgent", "immediate", "emergency", "deadline", "court", "notice"],
            "medium": ["soon", "important", "need", "required"],
            "low": ["curious", "want to know", "explain", "tell me"],
        }
        for level, keywords in urgency_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                urgency = level
                break

        return {
            "query_type": detected_type,
            "legal_domain": detected_domain,
            "urgency_level": urgency,
            "confidence": max_score / 10 if max_score > 0 else 0.5,
        }

    def extract_jurisdiction(self, text: str) -> Dict:
        text_lower = text.lower()
        jurisdictions = {
            "India": ["india", "indian", "ipc", "crpc", "constitution of india"],
            "USA": ["usa", "united states", "american", "us code", "federal"],
            "UK": ["uk", "united kingdom", "england", "british", "english law"],
            "Canada": ["canada", "canadian"],
            "Australia": ["australia", "australian"],
        }
        detected = None
        for country, keywords in jurisdictions.items():
            if any(keyword in text_lower for keyword in keywords):
                detected = country
                break

        state_pattern = re.compile(
            r"(in|of)\s+([A-Z][a-z]+)\s+(state|high court)", re.IGNORECASE
        )
        state_match = state_pattern.search(text)
        state = state_match.group(2) if state_match else None
        return {
            "country": detected,
            "state": state,
            "court_level": self._detect_court_level(text),
        }

    def _detect_court_level(self, text: str) -> str:
        text_lower = text.lower()
        if "supreme court" in text_lower:
            return "supreme"
        if "high court" in text_lower:
            return "high"
        if "district court" in text_lower:
            return "district"
        if "tribunal" in text_lower:
            return "tribunal"
        return "unspecified"

    def _load_stop_words(self) -> Dict:
        en_stop = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "from",
            "as",
            "is",
            "was",
            "are",
            "were",
            "be",
        }
        hi_stop = {"और", "की", "के", "में", "है", "को", "से", "का", "कक", "या", "यह", "वह"}
        return {"en": en_stop, "hi": hi_stop}

    def generate_embedding(self, text: str) -> List[float]:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
        embeddings = outputs.last_hidden_state.mean(dim=1)
        return embeddings[0].tolist()
