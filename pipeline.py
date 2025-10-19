import json
import os
import tempfile
from .file_converter import convert_to_images
from .image_to_json import extract_text_from_images
from .analyzers.BEA import analyze_break_even
from .analyzers.CBA import analyze_cost_benefit
from .analyzers.FeasibilityStudy import analyze_feasibility
from .analyzers.Financial_Ratio_Analysis import analyze_financial_ratios
from .analyzers.MarketAnalysis import analyze_market
from .analyzers.NPV_IRR import extract_npv_irr
from .analyzers.Revenue_Costs_Line_chart_or_Bar_chart_01 import analyze_financials
from .analyzers.RiskAnalysis import analyze_risk
from .analyzers.ROI_ import analyze_roi

def run_pipeline(file_path: r"app\EcoRide_PitchDeck.pdf"):
    # 1. Convert to images
    images = convert_to_images(file_path)

    # 2. Extract info → JSON-like dict
    extracted_data = extract_text_from_images(images)

    print(extracted_data)

    # 3. Save extracted_data to a temporary JSON file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as temp_file:
        json.dump(extracted_data, temp_file)
        temp_file_path = temp_file.name

    try:
        # 4. Run all analyzers
        analyzers = {
            "break_even_analysis": analyze_break_even,
            "cost_benefit_analysis": analyze_cost_benefit,
            "feasibility_study": analyze_feasibility,
            "financial_ratios": analyze_financial_ratios,
            "market_analysis": analyze_market,
            "npv_irr_analysis": extract_npv_irr,
            "financials": analyze_financials,
            "risk_analysis": analyze_risk,
            "roi_analysis": analyze_roi,
        }

        final_result = {}
        for name, analyzer_func in analyzers.items():
            try:
                result = analyzer_func(temp_file_path)
                final_result[name] = result
            except ValueError as e:
                # If no data found, skip this analyzer
                print(f"No data for {name}: {e}")
                continue

        return final_result

    finally:
        # Clean up temporary file
        os.unlink(temp_file_path)
