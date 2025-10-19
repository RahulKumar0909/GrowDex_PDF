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
class FinancialRatioDataPoint(BaseModel):
    ratio: str
    value: Optional[float] = None
    unit: Optional[str] = None
    commentary: Optional[str] = None

class FinancialRatioAnalysis(BaseModel):
    title: str
    summary: Optional[str] = None
    chart_type: Literal["bar"]
    x_axis: str
    y_axis: str
    data: Optional[List[FinancialRatioDataPoint]] = None


def analyze_financial_ratios(input_file: str) -> dict:
    """
    Analyzes the input JSON file for Financial Ratio data using AI model.

    Args:
        input_file (str): Path to the input JSON file containing PitchDeck data.

    Returns:
        dict: Extracted Financial Ratio Analysis data.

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
    You are a financial analyst. You are given a JSON file containing startup or founder pitch deck data.

    Your task:
    - Perform Financial Ratio Analysis using the data provided.
    - Identify key ratios including:
      - Liquidity: Current Ratio, Quick Ratio
      - Profitability: Net Profit Margin, Gross Margin, ROE, ROA
      - Efficiency: Inventory Turnover, Receivables Turnover
      - Leverage: Debt to Equity, Interest Coverage
    - Include ratio name, value, unit (if any), and commentary.
    - If ratios are over time, extract as time-series.

    Output Format (strict JSON):
    {{
      "title": "Financial Ratio Analysis",
      "summary": "Brief overview of key financial ratios and observations",
      "chart_type": "bar",
      "x_axis": "Ratios",
      "y_axis": "Values",
      "data": [
        {{
          "ratio": "Current Ratio",
          "value": 1.5,
          "unit": null,
          "commentary": "Adequate liquidity"
        }},
        {{
          "ratio": "Net Profit Margin",
          "value": 20,
          "unit": "%",
          "commentary": "Good profitability"
        }}
      ]
    }}

    Rules:
    - Include only explicitly mentioned ratios from input.
    - Do NOT infer or generate numbers.
    - If no financial ratio data is found, reply exactly with: No data present

    Input:
    {Input}
    """
    )

    parser = PydanticOutputParser(pydantic_object=FinancialRatioAnalysis)

    # ----------------- Model Call -----------------
    input_text = prompt.format(Input=json.dumps(PitchDeck_data, ensure_ascii=False))
    message = HumanMessage(content=input_text)
    response = model.invoke([message])
    raw_json = response.content.strip()

    # ----------------- Handle empty / missing data -----------------
    if not raw_json:
        raise ValueError("Model returned empty response.")
    if raw_json.lower() == "no data present":
        raise ValueError("No Financial Ratio data found in the input JSON.")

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
        raise ValueError("Could not parse valid Financial Ratio data.")

    # ----------------- Extract valid data points -----------------
    valid_entries = []
    for entry in cleaned_data.get("data", []):
        if isinstance(entry, dict) and "ratio" in entry:
            valid_entries.append({
                "ratio": entry.get("ratio"),
                "value": entry.get("value"),
                "unit": entry.get("unit"),
                "commentary": entry.get("commentary"),
            })

    if not valid_entries:
        raise ValueError("No valid Financial Ratio entries found.")

    # ----------------- Build final data dict -----------------
    final_data = {
        "title": cleaned_data.get("title", "Financial Ratio Analysis"),
        "summary": cleaned_data.get("summary", None),
        "chart_type": cleaned_data.get("chart_type", "bar"),
        "x_axis": cleaned_data.get("x_axis", "Ratios"),
        "y_axis": cleaned_data.get("y_axis", "Values"),
        "data": valid_entries
    }

    return final_data
