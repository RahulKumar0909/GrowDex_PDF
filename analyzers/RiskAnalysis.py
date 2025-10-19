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

load_dotenv()

# ----------------- Pydantic Models -----------------
class RiskDataPoint(BaseModel):
    risk: str = Field(..., description="Description of the risk factor")
    category: Optional[str] = None
    probability: Optional[float] = None
    impact: Optional[float] = None
    severity_score: Optional[float] = None
    mitigation: Optional[str] = None

class RiskChartData(BaseModel):
    title: str
    summary: Optional[str] = None
    chart_type: Literal["bar", "radar"]
    x_axis: str
    y_axis: str
    data: Optional[List[RiskDataPoint]] = None

# ----------------- Function -----------------
def analyze_risk(input_file: str) -> dict:
    """
    Analyzes the input JSON file for Risk Analysis data using AI model.

    Args:
        input_file (str): Path to the input JSON file containing PitchDeck data.

    Returns:
        dict: The extracted Risk Analysis data.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: If the input file is empty, invalid JSON, or no data is found.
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
You are a data extraction assistant. You will be given a JSON file containing PitchDeck data from various slides.

Your task:
- Analyze the entire JSON carefully.
- Extract only data related to **Risk Analysis**.
- This includes risks, categories, probability, impact, severity, mitigation measures, and overall risk score.
- If risks are presented over time or by category, extract in structured JSON suitable for bar or radar chart.

Output Format (if data exists):
{{
  "title": "Risk Analysis Overview",
  "summary": "Brief summary of key risks identified (optional)",
  "chart_type": "bar",
  "x_axis": "Risk Factors or Categories",
  "y_axis": "Impact / Probability / Severity",
  "data": [
    {{
      "risk": "Market volatility",
      "category": "Market Risk",
      "probability": 0.8,
      "impact": 0.9,
      "severity_score": 0.72,
      "mitigation": "Diversify portfolio and hedge key investments"
    }}
  ]
}}

Rules:
- Include only explicitly mentioned risks or mitigation strategies.
- Do NOT infer or generate new risks.
- Use numeric scales (0-1 or percentages) for probability/impact if available.
- If no relevant data found, reply exactly with: No data present

Input:
{Input}
"""
    )

    parser = PydanticOutputParser(pydantic_object=RiskChartData)

    # ----------------- Model Call -----------------
    input_text = prompt.format(Input=json.dumps(PitchDeck_data, ensure_ascii=False))
    message = HumanMessage(content=input_text)
    response = model.invoke([message])

    raw_json = response.content.strip()

    # ----------------- Handle empty or "No data" response -----------------
    if not raw_json:
        raise ValueError("Model returned empty response.")

    if raw_json.lower() == "no data present":
        raise ValueError("No relevant Risk Analysis data found in the input JSON.")

    # ----------------- Parse and clean JSON safely -----------------
    def parse_inner_json(raw_json_str):
        clean_str = raw_json_str.strip("`").replace("json\n", "").replace("```", "").strip()
        clean_str = re.sub(r',\s*([\]}])', r'\1', clean_str)

        try:
            data = json.loads(clean_str)
        except json.JSONDecodeError as e:
            print("⚠️ JSON Decode Error:", e)
            clean_str = clean_str.replace(",}", "}").replace(",]", "]")
            try:
                data = json.loads(clean_str)
            except json.JSONDecodeError:
                print("❌ Failed to recover JSON from model output.")
                return None
        return data

    cleaned_data = parse_inner_json(raw_json)
    if not cleaned_data:
        raise ValueError("Could not parse valid Risk Analysis chart data.")

    # ----------------- Filter valid entries -----------------
    valid_entries = []
    for entry in cleaned_data.get("data", []):
        if isinstance(entry, dict) and "risk" in entry:
            valid_entries.append({
                "risk": entry.get("risk"),
                "category": entry.get("category"),
                "probability": entry.get("probability"),
                "impact": entry.get("impact"),
                "severity_score": entry.get("severity_score"),
                "mitigation": entry.get("mitigation"),
            })

    if not valid_entries:
        raise ValueError("No valid Risk Analysis entries found.")

    cleaned_data["data"] = valid_entries

    # ----------------- Return final structured data -----------------
    final_data = {
        "title": cleaned_data.get("title", "Risk Analysis Overview"),
        "summary": cleaned_data.get("summary", None),
        "chart_type": cleaned_data.get("chart_type", "bar"),
        "x_axis": cleaned_data.get("x_axis", "Risk Factors or Categories"),
        "y_axis": cleaned_data.get("y_axis", "Impact / Probability / Severity"),
        "data": valid_entries
    }

    return final_data

