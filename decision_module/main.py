import argparse
import json

from input_adapter import load_input
from environment_analyzer import analyze_environment
from decision_engine import make_decision


def run(input_path: str) -> dict:
    raw_data = load_input(input_path)
    environment = analyze_environment(raw_data)
    decision = make_decision(environment)

    result = {
        "environment": {
            "lane_detected": environment.lane_detected,
            "road_clear": environment.road_clear,
            "safe_path_confirmed": environment.safe_path_confirmed,
            "hazard_in_path": environment.hazard_in_path,
            "detected_objects": environment.detected_objects,
        },
        "decision": decision.to_dict(),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Swati's autonomous-driving decision module"
    )
    parser.add_argument(
        "--input",
        default="sample_input.json",
        help="Path to the input JSON file",
    )
    args = parser.parse_args()

    try:
        output = run(args.input)
        print(json.dumps(output, indent=4))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Input error: {error}")
        raise SystemExit(1)
