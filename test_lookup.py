import os
import re
import pandas as pd

STATE_CODES = {
    "DL": "Delhi",
    "MH": "Maharashtra",
    "UP": "Uttar Pradesh",
    "TN": "Tamil Nadu",
    "KA": "Karnataka",
    "CH": "Chandigarh",
    "RJ": "Rajasthan",
    "PB": "Punjab",
    "WB": "West Bengal",
    "HR": "Haryana",
    "GJ": "Gujarat",
    "KL": "Kerala",
}

def parse_plate(text):
    if not text:
        return "", "", ""
    s = re.sub(r'[^A-Za-z0-9]', '', str(text)).upper()
    state = s[:2] if len(s) >= 2 else ""
    district = s[2:4] if len(s) >= 4 else ""
    return s, state, district


def lookup_registry(normalized_plate):
    try:
        csv_path = os.path.join(os.getcwd(), "plate_registry.csv")
        if not os.path.exists(csv_path):
            print("No plate_registry.csv found at", csv_path)
            return None
        df = pd.read_csv(csv_path, dtype=str)
        df['plate_norm'] = df['plate'].str.replace(r'[^A-Za-z0-9]', '', regex=True).str.upper()
        row = df[df['plate_norm'] == normalized_plate]
        if row.empty:
            return None
        rec = row.iloc[0].to_dict()
        rec.pop('plate_norm', None)
        return rec
    except Exception as e:
        print('Lookup error:', e)
        return None

if __name__ == '__main__':
    samples = [
        'MH12AB1234',
        ' MH-12-AB 1234 ',
        'DL4CAB0001',
        'ka05mn9999',
        'UNKNOWN'
    ]

    for s in samples:
        norm, state_code, district = parse_plate(s)
        state = STATE_CODES.get(state_code, 'Unknown')
        registry = lookup_registry(norm)
        print('Input:', s)
        print(' -> Normalized:', norm)
        print(' -> State code:', state_code, '| State:', state)
        print(' -> District code:', district)
        print(' -> Registry entry:', registry)
        print('---')
