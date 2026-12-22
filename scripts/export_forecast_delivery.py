"""Export and validate the proposed dashboard manifest and Tunisia probability COG."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jsonschema import Draft202012Validator
from src.geospatial.forecast_raster import export_delivery


def main():
    root=Path(__file__).resolve().parents[1]
    payload=json.loads((root/'artifacts/tunisia_forecast_latest.json').read_text())
    payload['input_days']=json.loads((root/'artifacts/protocol_v2/protocol.json').read_text())['sequence_length'] if 'convlstm' in payload['model'] else 1
    manifest=export_delivery(payload,root/'artifacts/forecast_delivery')
    schema=json.loads((root/'docs/contracts/forecast.schema.json').read_text())
    Draft202012Validator(schema,format_checker=Draft202012Validator.FORMAT_CHECKER).validate(manifest)
    print(json.dumps(dict(forecast_id=manifest['forecast_id'],raster=manifest['raster'],validated=True),indent=2))


if __name__=='__main__':main()
