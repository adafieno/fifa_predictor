import httpx
from bs4 import BeautifulSoup
import re

url = 'https://en.wikipedia.org/wiki/Didier_Deschamps'
headers = {'User-Agent': 'Mozilla/5.0'}

response = httpx.get(url, headers=headers, timeout=30)
soup = BeautifulSoup(response.content, 'html.parser')

print("="*80)
print("SEARCHING FOR WORLD CUP TOURNAMENT DATA")
print("="*80)

# Look for any mention of World Cup years/tournaments in the managerial section
text = soup.get_text()

# Find World Cup mentions with years
wc_patterns = [
    r'(20\d{2})\s+FIFA World Cup',
    r'World Cup\s+(20\d{2})',
    r'(20\d{2})\s+World Cup',
]

print("\n1. World Cup mentions with years:")
print("-"*80)
for pattern in wc_patterns:
    matches = re.findall(pattern, text)
    if matches:
        print(f"  Pattern '{pattern}': {set(matches)}")

# Look for honors/achievements section
print("\n2. HONORS/ACHIEVEMENTS SECTIONS:")
print("-"*80)
for heading in soup.find_all(['h2', 'h3', 'h4']):
    heading_text = heading.get_text(strip=True).lower()
    if any(word in heading_text for word in ['honors', 'honours', 'achievement', 'trophy', 'titles']):
        print(f"\n  {heading.get_text(strip=True)}")
        
        # Get next element (could be list or table)
        next_elem = heading.find_next(['ul', 'dl', 'table'])
        if next_elem and next_elem.name in ['ul', 'dl']:
            items = next_elem.find_all('li')[:10]  # First 10 items
            for item in items:
                item_text = item.get_text(strip=True)
                if 'world cup' in item_text.lower():
                    print(f"    - {item_text[:100]}")

# Check infobox for specific details
print("\n3. INFOBOX - MANAGERIAL CAREER SECTION:")
print("-"*80)
infobox = soup.find('table', class_='infobox')
if infobox:
    in_managerial = False
    for row in infobox.find_all('tr'):
        text = row.get_text(strip=True)
        if 'Managerial career' in text:
            in_managerial = True
        elif in_managerial:
            if 'Medal record' in text or 'Honours' in text:
                break
            if text:
                print(f"  {text[:100]}")
