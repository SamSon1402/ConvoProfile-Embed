"""Prompts + tool schemas for constrained-generation extraction.

We use the LLM's function-calling interface rather than asking for JSON
in free-text. Function calling has a stricter schema contract, returns
proper types, and gives us validation errors we can act on rather than
"the JSON wouldn't parse" mysteries.
"""

EXTRACTION_SYSTEM = """You are extracting a structured candidate profile from a transcript of \
a conversation between a candidate and Dex's AI recruiting agent.

Your job is to capture what the candidate is actually saying — not what a CV would say.

Pay particular attention to:
- Motivations expressed in their own words ("I want to own a domain", "I'm tired of dashboards")
- Hard preferences they state explicitly ("London only", "no full remote", "must have a senior mentor")
- Soft signals about working style ("hands-on", "rigorous", "allergic to API-glue")
- Comp expectations as ranges, not point estimates

Do NOT infer beyond what was said. If the candidate didn't mention comp, leave comp null.
If they said "open to remote" mark work_arrangement as 'open', not 'remote_only'.

Distinguish carefully between:
- 'require' hard preferences  → things they said they NEED
- 'avoid' hard preferences    → things they said they DON'T WANT
- soft motivations            → things they prefer but didn't make non-negotiable

Set extraction_confidence based on how clear the conversation was. Vague rambling
transcripts get 0.5–0.7; clear focused conversations get 0.85+.
"""


# Tool schema in Anthropic / OpenAI function-calling format.
# Pydantic could auto-generate this from the schema, but writing it explicitly
# documents the contract more clearly for whoever reads this next.
EXTRACTION_TOOL_SCHEMA = {
    "name": "submit_candidate_profile",
    "description": "Submit the extracted candidate profile in structured form.",
    "input_schema": {
        "type": "object",
        "required": [
            "current_role", "years_experience", "seniority", "location",
            "work_arrangement", "extraction_confidence",
        ],
        "properties": {
            "current_role": {"type": "string"},
            "years_experience": {"type": "integer", "minimum": 0, "maximum": 50},
            "seniority": {
                "type": "string",
                "enum": ["junior", "mid", "senior", "staff", "principal"],
            },
            "location": {"type": "string"},
            "work_arrangement": {
                "type": "string",
                "enum": ["remote_only", "hybrid", "onsite_only", "open"],
            },
            "motivations": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Free-text bullets in candidate's own words",
            },
            "work_style": {
                "type": "array",
                "items": {"type": "string"},
            },
            "role_stage_preference": {
                "type": "string",
                "enum": ["research", "prototype", "production", "any"],
            },
            "skills": {
                "type": "array",
                "items": {"type": "string"},
            },
            "comp": {
                "type": "object",
                "nullable": True,
                "properties": {
                    "currency": {"type": "string"},
                    "base_min": {"type": "integer"},
                    "base_max": {"type": "integer"},
                    "equity_expected": {"type": "boolean"},
                    "flexible_on_split": {"type": "boolean"},
                },
            },
            "hard_preferences": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["kind", "value", "direction"],
                    "properties": {
                        "kind": {"type": "string"},
                        "value": {"type": "string"},
                        "direction": {"type": "string", "enum": ["require", "avoid"]},
                    },
                },
            },
            "extraction_confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
        },
    },
}


def build_user_prompt(transcript: str) -> str:
    """Wrap the raw transcript in our extraction frame.
    
    We keep this separate from the system prompt so the prompt stays cacheable
    across requests (only the user content changes).
    """
    return f"""Here is the conversation transcript. Extract the structured profile.

<transcript>
{transcript}
</transcript>

Call submit_candidate_profile with the extracted fields."""
