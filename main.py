import argparse
import json
import logging
from pathlib import Path
from src.license_plate.pipeline import LicensePlatePipeline, LicensePlatePipelineConfig

def main():
    parser = argparse.ArgumentParser(description="License Plate and Vehicle Brand Recognition")
    parser.add_argument("--source", default="0", help="Webcam index (0) or video/image path")
    parser.add_argument("--config", default="config.json", help="JSON configuration file")
    parser.add_argument("--no-display", action="store_true", help="Do not open preview window")
    parser.add_argument("--no-save", action="store_true", help="Do not save annotated output")
    args = parser.parse_args()

    values = {}
    cfg_path = Path(args.config)
    if cfg_path.exists():
        values = json.loads(cfg_path.read_text(encoding="utf-8"))
    values["show_window"] = not args.no_display and values.get("show_window", True)
    values["save_output"] = not args.no_save and values.get("save_output", True)
    config = LicensePlatePipelineConfig(**values)
    source = int(args.source) if args.source.isdigit() else args.source

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pipeline = LicensePlatePipeline(config)
    pipeline.run(source)

if __name__ == "__main__":
    main()
