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
class BreakEvenDataPoint(BaseModel):
    period: str = Field(..., description="Time identifier, e.g., year or quarter")
    break_even_units: Optional[float] = None
    total_revenue: Optional[float] = None
    total_cost: Optional[float] = None

class BreakEvenChartData(BaseModel):
    title: str
    single_values: Optional[dict] = None
    chart_type: Literal["line", "bar"]
    x_axis: str
    y_axis: str
    data: Optional[List[BreakEvenDataPoint]] = None

def analyze_break_even(input_file: str) -> dict:
    """
    Analyzes the input JSON file for Break-Even Analysis data using AI model.

    Args:
        input_file (str): Path to the input JSON file containing PitchDeck data.
        output_dir (str): Directory to save the output JSON file.

    Returns:
        dict: The extracted Break-Even Analysis data.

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
    - Extract only data related to **Break-Even Analysis (BEA)**.
    - This includes break-even point (units or revenue), fixed cost, variable cost, total revenue, total cost, and profit at break-even if available.
    - If the break-even point or related data is presented over time, extract it as time-series data suitable for a line or bar chart.
    - Also extract any single numeric break-even value if available.

    Output Format (if data exists):
    {{
      "title": "Break-Even Analysis",
      "single_values": {{
        "break_even_point_units": "<numeric value or None>",
        "break_even_point_revenue": "<numeric value or None>",
        "fixed_cost": "<numeric value or None>",
        "variable_cost_per_unit": "<numeric value or None>"
      }},
      "chart_type": "line",
      "x_axis": "Time period (e.g., Year or Quarter)",
      "y_axis": "Values in currency or units",
      "data": [
        {{
          "period": "2022",
          "break_even_units": 12000,
          "total_revenue": 240000,
          "total_cost": 240000
        }},
        {{
          "period": "2023",
          "break_even_units": 15000,
          "total_revenue": 300000,
          "total_cost": 300000
        }}
      ]
    }}

    Rules:
    - Include only explicitly mentioned break-even or cost/revenue data.
    - Do NOT infer or generate numbers.
    - If no relevant data found, reply exactly with: No data present

    Input:
    {Input}
    """
    )

    parser = PydanticOutputParser(pydantic_object=BreakEvenChartData)

    # ----------------- Model Call -----------------
    input_text = prompt.format(Input=json.dumps(PitchDeck_data, ensure_ascii=False))
    message = HumanMessage(content=input_text)
    response = model.invoke([message])

    raw_json = response.content.strip()

    # ----------------- Handle model response safely -----------------
    if not raw_json:
        raise ValueError("Model returned empty response.")

    if raw_json.lower() == "no data present":
        raise ValueError("No relevant Break-Even Analysis data found in the input JSON.")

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
        raise ValueError("Could not parse valid chart data.")

    # ----------------- Extract single and time-series values -----------------
    single_values = cleaned_data.get("single_values", {})

    valid_entries = []
    for entry in cleaned_data.get("data", []):
        if isinstance(entry, dict) and "period" in entry:
            valid_entries.append({
                "period": entry.get("period"),
                "break_even_units": entry.get("break_even_units"),
                "total_revenue": entry.get("total_revenue"),
                "total_cost": entry.get("total_cost"),
            })

    if not valid_entries and not single_values:
        raise ValueError("No valid Break Even data found.")

    # ----------------- Add metadata -----------------
    final_data = {
        "title": "Break-Even Analysis",
        "single_values": single_values if single_values else None,
        "chart_type": cleaned_data.get("chart_type", "line"),
        "x_axis": cleaned_data.get("x_axis", "Time period (e.g., Year or Quarter)"),
        "y_axis": cleaned_data.get("y_axis", "Values in currency or units"),
        "data": valid_entries if valid_entries else None
    }

    return final_data

# Example usage (uncomment to run as script)
# if __name__ == "__main__":
#     input_file = r"pitch_deck_gowdex\formatted_output_final.json"
#     output_dir = r"pitch_deck_gowdex\output_final"
#     analyze_break_even(input_file, output_dir)
