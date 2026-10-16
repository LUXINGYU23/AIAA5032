import json
from pathlib import Path

def test_candidates():
    payload=json.loads(Path("candidates.json").read_text())
    if isinstance(payload,dict):
        assert set(payload)=={'candidates'}
        payload=payload['candidates']
    assert isinstance(payload,list) and payload
    assert all(isinstance(row,dict) and "payload" in row for row in payload)

if __name__ == "__main__":
    test_candidates()
    print("Candidate envelope is well-formed; authoritative task validation happens at submission.")
