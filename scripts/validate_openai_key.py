import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    # dotenv is optional; continue if not installed
    pass

key = os.getenv('OPENAI_API_KEY')
if not key:
    print('OPENAI_API_KEY not found in environment or .env')
    raise SystemExit(1)

k = key.strip()
# basic heuristic checks
looks_like_key = k.startswith('sk-') and 30 <= len(k) <= 200
# mask the key for safe display
if len(k) > 8:
    masked = k[:4] + '...' + k[-4:]
else:
    masked = '***'

print('OPENAI_API_KEY found.')
print('Looks valid:', 'YES' if looks_like_key else 'NO')
print('Masked: ' + masked)

# return exit code 0 if passes heuristic, else 2
raise SystemExit(0 if looks_like_key else 2)
