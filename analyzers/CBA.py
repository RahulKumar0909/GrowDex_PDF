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
class CBADataPoint(BaseModel):
    period: str = Field(..., description="Time identifier, e.g., year or quarter")
    cost: Optional[float] = None
    benefit: Optional[float] = None
    net_benefit: Optional[float] = None
    cost_benefit_ratio: Optional[float] = None


class CBAChartData(BaseModel):
    title: str
    summary: Optional[dict] = None
    chart_type: Literal["bar", "line"]
    x_axis: str
    y_axis: str
    data: Optional[List[CBADataPoint]] = None


def analyze_cost_benefit(input_file: str) -> dict:
    """
    Analyzes the input JSON file for Cost-Benefit Analysis (CBA) data using AI model.

    Args:
        input_file (str): Path to the input JSON file containing PitchDeck data.

    Returns:
        dict: The extracted Cost-Benefit Analysis data.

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
    - Extract only the data related to Cost Benefit Analysis (CBA).
    - Specifically, extract data about Costs, Benefits, Net Benefit, or Cost Benefit Ratio (CBR).
    - If data is shown over time (e.g., yearly), structure it for a line or bar chart.
    - If only single numeric values are available, include them in a "summary" section.

    Output Format (if data exists):
    {{
      "title": "Cost Benefit Analysis (CBA)",
      "summary": {{
        "total_cost": "<numeric value or currency if available>",
        "total_benefit": "<numeric value or currency if available>",
        "net_benefit": "<numeric value or currency if available>",
        "cost_benefit_ratio": "<ratio if available>"
      }},
      "chart_type": "bar",
      "x_axis": "Time period (e.g., Year or Quarter)",
      "y_axis": "Value in currency or ratio",
      "data": [
        {{"period": "2020", "cost": 100000, "benefit": 150000, "net_benefit": 50000, "cost_benefit_ratio": 1.5}},
        {{"period": "2021", "cost": 120000, "benefit": 200000, "net_benefit": 80000, "cost_benefit_ratio": 1.67}}
      ]
    }}

    Rules:
    - Include only explicitly mentioned data.
    - Do NOT infer or assume missing values.
    - If no relevant data found, reply exactly with: No data present

    Input:
    {Input}
    """
    )

    parser = PydanticOutputParser(pydantic_object=CBAChartData)

    # ----------------- Model Call -----------------
    input_text = prompt.format(Input=json.dumps(PitchDeck_data, ensure_ascii=False))
    message = HumanMessage(content=input_text)
    response = model.invoke([message])
    raw_json = response.content.strip()

    # ----------------- Handle model response safely -----------------
    if not raw_json:
        raise ValueError("Model returned empty response.")

    if raw_json.lower() == "no data present":
        raise ValueError("No relevant Cost Benefit Analysis data found in the input JSON.")

    # ----------------- Parse and clean JSON safely -----------------
    def parse_inner_json(raw_json_str):
        clean_str = raw_json_str.strip("`").replace("json\n", "").replace("```", "").strip()
        clean_str = re.sub(r'"period":\s*"[^"]*",\s*"period":\s*"[^"]*",', '"period": "2024",', clean_str)
        clean_str = re.sub(r',\s*([\]}])', r'\1', clean_str)
        
        try:
            data = json.loads(clean_str)
        except json.JSONDecodeError as e:
            print("JSON Decode Error:", e)
            clean_str = clean_str.replace(",}", "}").replace(",]", "]")
            try:
                data = json.loads(clean_str)
            except json.JSONDecodeError:
                print("Failed to recover JSON from model output.")
                return None
        return data

    cleaned_data = parse_inner_json(raw_json)
    if not cleaned_data:
        raise ValueError("Could not parse valid CBA chart data.")

    # ----------------- Extract summary and time-series values -----------------
    summary = cleaned_data.get("summary", {})

    valid_entries = []
    for entry in cleaned_data.get("data", []):
        if isinstance(entry, dict) and "period" in entry:
            valid_entries.append({
                "period": entry.get("period"),
                "cost": entry.get("cost"),
                "benefit": entry.get("benefit"),
                "net_benefit": entry.get("net_benefit"),
                "cost_benefit_ratio": entry.get("cost_benefit_ratio"),
            })

    if not valid_entries and not summary:
        raise ValueError("No valid Cost–Benefit data found.")

    # ----------------- Add metadata -----------------
    final_data = {
        "title": "Cost Benefit Analysis (CBA)",
        "summary": summary if summary else None,
        "chart_type": cleaned_data.get("chart_type", "bar"),
        "x_axis": cleaned_data.get("x_axis", "Time period (e.g., Year or Quarter)"),
        "y_axis": cleaned_data.get("y_axis", "Value in currency or ratio"),
        "data": valid_entries if valid_entries else None
    }

    return final_data
