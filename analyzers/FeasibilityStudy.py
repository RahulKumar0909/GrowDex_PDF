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
class FeasibilityDataPoint(BaseModel):
    dimension: str = Field(..., description="Feasibility aspect, e.g., Technical, Financial, Market, Operational")
    score: Optional[float] = None
    rating: Optional[str] = None
    key_points: Optional[str] = None

class FeasibilityChartData(BaseModel):
    title: str
    summary: Optional[str] = None
    chart_type: Literal["bar"]
    x_axis: str
    y_axis: str
    data: Optional[List[FeasibilityDataPoint]] = None


def analyze_feasibility(input_file: str) -> dict:
    """
    Analyzes the input JSON file for Feasibility Study data using AI model.

    Args:
        input_file (str): Path to the input JSON file containing PitchDeck data.

    Returns:
        dict: Extracted Feasibility Study data.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: If the input file is empty, invalid JSON, or no data found.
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
    - Extract only the data related to Feasibility Study.
    - Include information about:
      - Technical feasibility (e.g., technology readiness, prototype availability)
      - Financial feasibility (e.g., estimated cost, funding required)
      - Market feasibility (e.g., target market size, adoption potential)
      - Operational feasibility (e.g., resource availability, implementation timeline)
    - If available, extract numeric feasibility scores or qualitative ratings (like "high", "medium", "low").

    Output Format (if data exists):
    {{
      "title": "Feasibility Study Summary",
      "summary": "Brief summary of overall feasibility and findings",
      "chart_type": "bar",
      "x_axis": "Feasibility Dimensions",
      "y_axis": "Feasibility Score or Rating",
      "data": [
        {{
          "dimension": "Technical Feasibility",
          "score": 0.85,
          "rating": "High",
          "key_points": "Technology is proven; prototype tested successfully."
        }},
        {{
          "dimension": "Financial Feasibility",
          "score": 0.7,
          "rating": "Moderate",
          "key_points": "Initial funding required; projected ROI of 20%."
        }}
      ]
    }}

    Rules:
    - Include only explicitly mentioned feasibility details.
    - Do NOT infer or generate data.
    - If no relevant feasibility info is found, reply exactly with: No data present

    Input:
    {Input}
    """
    )

    parser = PydanticOutputParser(pydantic_object=FeasibilityChartData)

    # ----------------- Model Call -----------------
    input_text = prompt.format(Input=json.dumps(PitchDeck_data, ensure_ascii=False))
    message = HumanMessage(content=input_text)
    response = model.invoke([message])
    raw_json = response.content.strip()

    # ----------------- Handle model response safely -----------------
    if not raw_json:
        raise ValueError("Model returned empty response.")

    if raw_json.lower() == "no data present":
        raise ValueError("No relevant Feasibility Study data found in the input JSON.")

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
        raise ValueError("Could not parse valid Feasibility Study data.")

    # ----------------- Extract valid data points -----------------
    valid_entries = []
    for entry in cleaned_data.get("data", []):
        if isinstance(entry, dict) and "dimension" in entry:
            valid_entries.append({
                "dimension": entry.get("dimension"),
                "score": entry.get("score"),
                "rating": entry.get("rating"),
                "key_points": entry.get("key_points"),
            })

    if not valid_entries:
        raise ValueError("No valid Feasibility entries found.")

    # ----------------- Build final data dict -----------------
    final_data = {
        "title": cleaned_data.get("title", "Feasibility Study Summary"),
        "summary": cleaned_data.get("summary", None),
        "chart_type": cleaned_data.get("chart_type", "bar"),
        "x_axis": cleaned_data.get("x_axis", "Feasibility Dimensions"),
        "y_axis": cleaned_data.get("y_axis", "Feasibility Score or Rating"),
        "data": valid_entries
    }

    return final_data
