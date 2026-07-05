import httpx
from bs4 import BeautifulSoup
import re

url = 'https://en.wikipedia.org/wiki/Lionel_Scaloni'
response = httpx.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30)
soup = BeautifulSoup(response.content, 'html.parser')

print("="*80)
print("SEARCHING FOR '2022' AND 'WORLD CUP' CONTEXT")
print("="*80)

# Get all text and find contexts around 2022 World Cup
text = soup.get_text()
pattern = r'.{100}2022 FIFA World Cup.{100}'
matches = re.findall(pattern, text, re.IGNORECASE)

for i, match in enumerate(matches[:5], 1):
    print(f"\nContext {i}:")
    print(match.strip())

print("\n" + "="*80)
print("LOOKING FOR 'WINNER' OR 'CHAMPION' NEAR WORLD CUP")
print("="*80)

# Look for paragraphs/sections that mention winning
for p in soup.find_all(['p', 'li']):
    p_text = p.get_text()
    if '2022' in p_text and 'world cup' in p_text.lower():
        if any(word in p_text.lower() for word in ['winner', 'champion', 'won', 'victory']):
            print(f"\n• {p_text.strip()[:200]}")

print("\n" + "="*80)
print("CHECKING INFOBOX")
print("="*80)

infobox = soup.find('table', class_='infobox')
if infobox:
    for row in infobox.find_all('tr'):
        row_text = row.get_text()
        if 'world cup' in row_text.lower() or '2022' in row_text:
            print(f"  {row_text.strip()[:150]}")
