import json
import os
import re
from typing import List, Optional, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

# ----------------- Load environment -----------------
load_dotenv()

# ----------------- Pydantic Models -----------------
class MarketDataPoint(BaseModel):
    aspect: str
    value: Optional[float] = None
    unit: Optional[str] = None
    commentary: Optional[str] = None

class MarketAnalysis(BaseModel):
    title: str
    summary: Optional[str] = None
    chart_type: Literal["bar"]
    x_axis: str
    y_axis: str
    data: Optional[List[MarketDataPoint]] = None

def analyze_market(input_file: str) -> dict:
    """
    Analyzes the input JSON file for Market Analysis data using AI model.

    Args:
        input_file (str): Path to JSON file containing PitchDeck data.

    Returns:
        dict: Extracted Market Analysis data.

    Raises:
        FileNotFoundError: If input file does not exist.
        ValueError: If file is empty, invalid JSON, or no data found.
    """
    # ----------------- Model init -----------------
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-pro",
        temperature=0,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    # ----------------- Load input JSON safely -----------------
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"File not found: {input_file}")

    try:
        with open(input_file, "r", encoding="utf-8") as f:
            file_content = f.read().strip()
            if not file_content:
                raise ValueError("Empty JSON file. No data to process.")
            PitchDeck_data = json.loads(file_content)
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON format. Please check the input file.")

    if not PitchDeck_data:
        raise ValueError("JSON file is empty. No data found.")

    # ----------------- Prompt -----------------
    prompt = PromptTemplate(
        input_variables=["Input"],
        template="""
You are a market research expert. You are given a JSON file containing startup or founder pitch deck data.

Your task:
- Perform Market Analysis based on the data.
- Extract insights on:
  - Market size and growth potential
  - Target audience / customer segments
  - Competitors and competitive landscape
  - Market trends and emerging opportunities
  - Key assumptions and observations
- Include numeric data if available (market size, CAGR).

Output Format (strict JSON):
{{
  "title": "Market Analysis",
  "summary": "Brief overview of the market, key trends and observations",
  "chart_type": "bar",
  "x_axis": "Market Segments / Variables",
  "y_axis": "Values / Metrics",
  "data": [
    {{
      "aspect": "Market Size",
      "value": 50000000,
      "unit": "USD",
      "commentary": "Total TAM for FY2025"
    }}
  ]
}}

Rules:
- Include only explicitly mentioned data.
- Do NOT infer numbers if not present.
- If no market information is found, reply exactly with: No data present

Input:
{Input}
"""
    )

    parser = PydanticOutputParser(pydantic_object=MarketAnalysis)

    # ----------------- Model Call -----------------
    input_text = prompt.format(Input=json.dumps(PitchDeck_data, ensure_ascii=False))
    message = HumanMessage(content=input_text)
    response = model.invoke([message])
    raw_json = response.content.strip()

    # ----------------- Handle empty / missing data -----------------
    if not raw_json:
        raise ValueError("Model returned empty response.")
    if raw_json.lower() == "no data present":
        raise ValueError("No relevant Market Analysis data found in the input JSON.")

    # ----------------- Parse and clean JSON safely -----------------
    def parse_inner_json(raw_json_str):
        clean_str = raw_json_str.strip("`").replace("json\n", "").replace("```", "").strip()
        clean_str = re.sub(r',\s*([\]}])', r'\1', clean_str)
        try:
            data = json.loads(clean_str)
        except json.JSONDecodeError:
            clean_str = clean_str.replace(",}", "}").replace(",]", "]")
            try:
                data = json.loads(clean_str)
            except json.JSONDecodeError:
                print("⚠️ Failed to recover JSON from model output.")
                return None
        return data

    cleaned_data = parse_inner_json(raw_json)
    if not cleaned_data:
        raise ValueError("Could not parse valid Market Analysis data.")

    # ----------------- Extract valid data points -----------------
    valid_entries = []
    for entry in cleaned_data.get("data", []):
        if isinstance(entry, dict) and "aspect" in entry:
            valid_entries.append({
                "aspect": entry.get("aspect"),
                "value": entry.get("value"),
                "unit": entry.get("unit"),
                "commentary": entry.get("commentary"),
            })

    if not valid_entries:
        raise ValueError("No valid Market Analysis entries found.")

    # ----------------- Build final data dict -----------------
    final_data = {
        "title": cleaned_data.get("title", "Market Analysis"),
        "summary": cleaned_data.get("summary", None),
        "chart_type": cleaned_data.get("chart_type", "bar"),
        "x_axis": cleaned_data.get("x_axis", "Market Segments / Variables"),
        "y_axis": cleaned_data.get("y_axis", "Values / Metrics"),
        "data": valid_entries
    }

    return final_data
