import json
import os
import re
from typing import List, Optional, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# ----------------- Pydantic Models -----------------
class FinancialDataPoint(BaseModel):
    period: str = Field(..., description="Time identifier, e.g., year or quarter")
    revenue: Optional[float] = None
    cost: Optional[float] = None
    expenses: Optional[float] = None
    profit_loss: Optional[float] = None

class FinancialChartData(BaseModel):
    title: str
    chart_type: Literal["line", "bar"]
    x_axis: str
    y_axis: str
    data: Optional[List[FinancialDataPoint]] = None

# ----------------- Function -----------------
def analyze_financials(input_file: str) -> dict:
    """
    Analyzes the input JSON file for Revenue, Cost, Expenses, and Profit/Loss data using AI model.

    Args:
        input_file (str): Path to the input JSON file containing PitchDeck data.

    Returns:
        dict: The extracted financial data.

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
- Analyze the JSON content carefully.
- Extract only the data related to Revenue, Cost, Expenses, or Profit/Loss.
- If the data contains these metrics over time, extract them in a structured JSON format suitable for a Line or Bar chart.

Output Format (if data exists):
{{
  "chart_type": "line",
  "title": "Revenue and Cost over Time",
  "x_axis": "Time period (e.g., Year or Quarter)",
  "y_axis": "Value in currency (e.g., USD)",
  "data": [
    {{"period": "2020", "revenue": 120000, "cost": 90000}},
    {{"period": "2021", "revenue": 200000, "cost": 130000}}
  ]
}}

Rules:
- Include only numeric or time-based data.
- If no relevant data found, reply exactly with: No data present
- Do not generate or assume values.

Input:
{Input}
"""
    )

    parser = PydanticOutputParser(pydantic_object=FinancialChartData)

    # ----------------- Model Call -----------------
    input_text = prompt.format(Input=json.dumps(PitchDeck_data, ensure_ascii=False))
    message = HumanMessage(content=input_text)
    response = model.invoke([message])

    raw_json = response.content.strip()

    # ----------------- Handle empty or "No data" response -----------------
    if not raw_json:
        raise ValueError("Model returned empty response.")

    if raw_json.lower() == "no data present":
        raise ValueError("No relevant financial data found in the input JSON.")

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
        raise ValueError("Could not parse valid financial chart data.")

    # ----------------- Filter valid entries -----------------
    valid_entries = []
    for entry in cleaned_data.get("data", []):
        if isinstance(entry, dict) and "period" in entry:
            valid_entries.append({
                "period": entry.get("period"),
                "revenue": entry.get("revenue"),
                "cost": entry.get("cost"),
                "expenses": entry.get("expenses"),
                "profit_loss": entry.get("profit_loss"),
            })

    if not valid_entries:
        raise ValueError("No valid financial data entries found.")

    cleaned_data["data"] = valid_entries

    # ----------------- Return final structured data -----------------
    final_data = {
        "title": cleaned_data.get("title", "Revenue and Cost over Time"),
        "chart_type": cleaned_data.get("chart_type", "line"),
        "x_axis": cleaned_data.get("x_axis", "Time period (e.g., Year or Quarter)"),
        "y_axis": cleaned_data.get("y_axis", "Value in currency (e.g., USD)"),
        "data": valid_entries
    }

    return final_data

