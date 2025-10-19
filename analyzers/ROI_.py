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
class ROIDataPoint(BaseModel):
    period: str = Field(..., description="Time identifier, e.g., year or quarter")
    roi: Optional[float] = None
    payback_period: Optional[float] = None

class ROIChartData(BaseModel):
    title: str
    single_values: Optional[dict] = None
    chart_type: Literal["line"]
    x_axis: str
    y_axis: str
    data: Optional[List[ROIDataPoint]] = None

# ----------------- Function -----------------
def analyze_roi(input_file: str) -> dict:
    """
    Analyzes the input JSON file for ROI and Payback Period data using AI model.

    Args:
        input_file (str): Path to the input JSON file containing PitchDeck data.

    Returns:
        dict: The extracted ROI and Payback Period data.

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
- Extract only the data related to ROI (Return on Investment) and/or Payback Period.
- If ROI or Payback values are presented over time, extract them as time-series data suitable for a line chart.
- Also extract any single numeric ROI or Payback value if mentioned.

Output Format (if data exists):
{{
  "title": "ROI and Payback Analysis",
  "single_values": {{
    "roi": "<numeric value or percentage if available>",
    "payback_period": "<time duration if available>"
  }},
  "chart_type": "line",
  "x_axis": "Time period (e.g., Year or Quarter)",
  "y_axis": "ROI or Payback Value",
  "data": [
    {{"period": "2020", "roi": 25, "payback_period": 3}}
  ]
}}

Rules:
- Include only explicitly mentioned ROI or Payback data.
- Do NOT infer or generate numbers.
- If both ROI and Payback exist, include both.
- If none found, reply exactly with: No data present

Input:
{Input}
"""
    )

    parser = PydanticOutputParser(pydantic_object=ROIChartData)

    # ----------------- Model Call -----------------
    input_text = prompt.format(Input=json.dumps(PitchDeck_data, ensure_ascii=False))
    message = HumanMessage(content=input_text)
    response = model.invoke([message])

    raw_json = response.content.strip()

    # ----------------- Handle empty or "No data" response -----------------
    if not raw_json:
        raise ValueError("Model returned empty response.")
    if raw_json.lower() == "no data present":
        raise ValueError("No relevant ROI or Payback data found in the input JSON.")

    # ----------------- Parse and clean JSON safely -----------------
    def parse_inner_json(raw_json_str):
        clean_str = raw_json_str.strip("`").replace("json\n", "").replace("```", "").strip()
        clean_str = re.sub(r'"period":\s*"[^"]*",\s*"period":\s*"[^"]*",', '"period": "2024",', clean_str)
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
        raise ValueError("Could not parse valid ROI/Payback chart data.")

    # ----------------- Extract single and time-series values -----------------
    single_values = {}
    for key in ["roi", "payback_period"]:
        if key in cleaned_data and isinstance(cleaned_data[key], (int, float, str)):
            single_values[key] = cleaned_data[key]

    valid_entries = []
    for entry in cleaned_data.get("data", []):
        if isinstance(entry, dict) and "period" in entry and ("roi" in entry or "payback_period" in entry):
            valid_entries.append({
                "period": entry.get("period"),
                "roi": entry.get("roi"),
                "payback_period": entry.get("payback_period"),
            })

    if not valid_entries and not single_values:
        raise ValueError("No valid ROI or Payback entries found.")

    # ----------------- Return final structured data -----------------
    final_data = {
        "title": "ROI and Payback Analysis",
        "single_values": single_values if single_values else None,
        "chart_type": "line",
        "x_axis": "Time period (e.g., Year or Quarter)",
        "y_axis": "ROI or Payback Value",
        "data": valid_entries if valid_entries else None
    }

    return final_data

