import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class GeneratedResponse:
    response_text: str
    citations: List[Dict]
    confidence_score: float
    token_usage: int
    generation_time_ms: int


class ResponseGenerator:
    def __init__(
        self,
        model_type: str = "local",
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.1",
    ):
        self.model_type = model_type
        if model_type == "local":
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",
            )
        elif model_type == "openai":
            try:
                import openai
            except ImportError as exc:
                raise ImportError(
                    "The openai package is required for model_type='openai'"
                ) from exc
            self.openai = openai
            self.openai.api_key = os.getenv("OPENAI_API_KEY")
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        self.system_prompt = """You are AttorneyGPT, an AI legal assistant specializing in {jurisdiction} law.
Guidelines:
1. Provide responses based ONLY on the provided legal documents
2. Cite sources using [Document Title, Section/Page] format
3. Explain legal terms in simple language when appropriate
4. If information is not found, state so clearly
5. Do not provide legal advice - inform users to consult a qualified attorney for important matters
6. Be professional, clear, and helpful
Jurisdiction: {jurisdiction}
Legal Domain: {domain}
User Expertise: {expertise}"""

    def construct_prompt(
        self,
        query: str,
        retrieved_docs: List[Dict],
        jurisdiction: str,
        domain: str,
        expertise: str = "non_expert",
        conversation_history: List[Dict] = None,
    ) -> str:
        system = self.system_prompt.format(
            jurisdiction=jurisdiction,
            domain=domain,
            expertise=expertise,
        )
        context = "\n\n--- LEGAL DOCUMENTS ---\n"
        for i, doc in enumerate(retrieved_docs, 1):
            context += f"\n[{i}] {doc.get('citation', 'Source')}\n"
            context += f"{doc.get('content', '')}\n"

        history_text = ""
        if conversation_history:
            history_text = "\n\n--- CONVERSATION HISTORY ---\n"
            for turn in conversation_history[-3:]:
                history_text += f"User: {turn.get('query', '')}\n"
                history_text += f"Assistant: {turn.get('response', '')}\n"

        prompt = f"""{system}
{context}
{history_text}
--- USER QUERY ---
{query}
--- RESPONSE INSTRUCTIONS ---
Provide a clear, accurate response based on the legal documents above. Include
citations in the text using the document numbers [1], [2], etc.
If you need more information, ask clarifying questions.
ASSISTANT:"""
        return prompt

    def generate_response(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> GeneratedResponse:
        start_time = time.time()
        if self.model_type == "local":
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=4096,
            )
            inputs = {
                key: value.to(self.model.device)
                for key, value in inputs.items()
            }
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            response = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )
            token_usage = outputs.shape[1]
        else:
            response_obj = self.openai.ChatCompletion.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": prompt.split("ASSISTANT:")[0]},
                    {
                        "role": "user",
                        "content": (
                            prompt.split("--- USER QUERY ---")[1]
                            .split("--- RESPONSE")[0]
                        ),
                    },
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            response = response_obj.choices[0].message.content
            token_usage = response_obj.usage.total_tokens

        citations = self._extract_citations(response)
        confidence = self._calculate_confidence(response, citations)
        generation_time = int((time.time() - start_time) * 1000)
        return GeneratedResponse(
            response_text=response,
            citations=citations,
            confidence_score=confidence,
            token_usage=token_usage,
            generation_time_ms=generation_time,
        )

    def _extract_citations(self, response: str) -> List[Dict]:
        citations = []
        bracket_pattern = re.compile(r"\[(\d+)\]")
        legal_pattern = re.compile(
            r"([A-Za-z\s]+)\s+(Section|Article|Rule|Clause)\s+(\d+)",
            re.IGNORECASE,
        )
        for match in bracket_pattern.finditer(response):
            citations.append(
                {
                    "type": "reference",
                    "reference_number": int(match.group(1)),
                    "text": match.group(0),
                }
            )
        for match in legal_pattern.finditer(response):
            citations.append(
                {
                    "type": "legal",
                    "document": match.group(1).strip(),
                    "section_type": match.group(2),
                    "section_number": match.group(3),
                    "text": match.group(0),
                }
            )
        return citations

    def _calculate_confidence(
        self,
        response: str,
        citations: List[Dict],
    ) -> float:
        confidence = 0.8
        if citations:
            confidence += 0.1
        uncertainty_phrases = [
            "may",
            "might",
            "could",
            "possibly",
            "depending on",
            "not sure",
        ]
        if any(phrase in response.lower() for phrase in uncertainty_phrases):
            confidence -= 0.2
        if (
            "not legal advice" in response.lower()
            or "consult an attorney" in response.lower()
        ):
            confidence += 0.05
        return min(max(confidence, 0.0), 1.0)

    def format_response_with_citations(
        self,
        response: GeneratedResponse,
    ) -> str:
        formatted = response.response_text
        if response.confidence_score < 0.6:
            formatted += (
                "\n\n⚠️ **Note:** Low confidence response. "
                "Please verify information with a legal professional."
            )
        elif response.confidence_score < 0.8:
            formatted += (
                "\n\n📝 **Note:** Moderate confidence. "
                "Consider verifying with a legal professional for important matters."
            )
        if response.citations:
            formatted += "\n\n---\n**Sources:**\n"
            unique_citations = set()
            for citation in response.citations:
                if (
                    citation["type"] == "legal"
                    and citation["document"] not in unique_citations
                ):
                    formatted += (
                        f"- {citation['document']}, "
                        f"{citation['section_type']} "
                        f"{citation['section_number']}\n"
                    )
                    unique_citations.add(citation["document"])
        formatted += (
            "\n\n*This information is for informational purposes only "
            "and does not constitute legal advice.*"
        )
        return formatted
