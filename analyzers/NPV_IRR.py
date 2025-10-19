import json
import os
import re
from typing import List, Optional, Literal
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# ----------------- Pydantic Models -----------------
class NPVIDRDataPoint(BaseModel):
    period: str
    npv: Optional[float] = None
    irr: Optional[float] = None

class NPVIDRAnalysis(BaseModel):
    title: str
    single_values: Optional[dict] = None
    chart_type: Literal["line"]
    x_axis: str
    y_axis: str
    data: Optional[List[NPVIDRDataPoint]] = None

parser = PydanticOutputParser(pydantic_object=NPVIDRAnalysis)

def extract_npv_irr(input_file: str) -> dict:
    """Extracts NPV & IRR data from PitchDeck JSON using AI model."""
    
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"File not found: {input_file}")
    
    with open(input_file, "r", encoding="utf-8") as f:
        content = f.read().strip()
        if not content:
            raise ValueError("Empty JSON file.")
        data = json.loads(content)

    if not data:
        raise ValueError("No data in JSON.")

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-pro",
        temperature=0,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    prompt = PromptTemplate(
        input_variables=["Input"],
        template="""
You are a financial analyst. Extract NPV & IRR from the JSON pitch deck data.
Output strict JSON:
{{
  "title": "NPV & IRR Analysis",
  "single_values": {{}},
  "chart_type": "line",
  "x_axis": "Time period (e.g., Year or Quarter)",
  "y_axis": "Value",
  "data": []
}}
Rules:
- Include only explicitly mentioned NPV or IRR.
- If none found, reply: No data present
Input:
{Input}
"""
    )

    message = HumanMessage(content=prompt.format(Input=json.dumps(data, ensure_ascii=False)))
    response = model.invoke([message])
    raw_json = response.content.strip()

    if not raw_json or raw_json.lower() == "no data present":
        raise ValueError("No NPV/IRR data found in input.")

    # Clean & parse JSON
    def parse_json(raw_str):
        clean = raw_str.strip("`").replace("json\n", "").replace("```", "").strip()
        clean = re.sub(r',\s*([\]}])', r'\1', clean)
        try:
            return json.loads(clean)
        except json.JSONDecodeError:
            clean = clean.replace(",}", "}").replace(",]", "]")
            return json.loads(clean)

    cleaned_data = parse_json(raw_json)

    # Extract valid entries
    single_values = {k: v for k, v in cleaned_data.get("single_values", {}).items() if isinstance(v, (int, float))}
    valid_entries = [
        {"period": e.get("period"), "npv": e.get("npv"), "irr": e.get("irr")}
        for e in cleaned_data.get("data", []) if "period" in e and ("npv" in e or "irr" in e)
    ]

    if not single_values and not valid_entries:
        raise ValueError("No valid NPV/IRR entries found.")

    final = {
        "title": cleaned_data.get("title", "NPV & IRR Analysis"),
        "single_values": single_values or None,
        "chart_type": cleaned_data.get("chart_type", "line"),
        "x_axis": cleaned_data.get("x_axis", "Time period (e.g., Year or Quarter)"),
        "y_axis": cleaned_data.get("y_axis", "Value"),
        "data": valid_entries or None
    }

    # Save output
    output_dir = os.path.join(os.path.dirname(input_file), "output_final")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "NPV_IRR_Analysis.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=4)

    print(f"✅ NPV & IRR data saved in '{output_path}'")
    
    return final
