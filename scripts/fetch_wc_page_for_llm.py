"""Fetch World Cup squad pages for LLM reading"""
import httpx
from bs4 import BeautifulSoup
import sys

sys.stdout.reconfigure(encoding='utf-8')

# Fetch 2022 WC squads page
url = 'https://en.wikipedia.org/wiki/2022_FIFA_World_Cup_squads'
response = httpx.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30, follow_redirects=True)
soup = BeautifulSoup(response.content, 'html.parser')

# Remove navigation, references, and other non-content
for element in soup.find_all(['script', 'style', 'nav', 'footer']):
    element.decompose()

# Get main content
content = soup.find('div', {'id': 'mw-content-text'})
if content:
    # Extract text in a readable format
    text = content.get_text('\n', strip=True)
    
    # Focus on the squads section (after table of contents, before references)
    parts = text.split('References')
    if len(parts) > 0:
        squads_text = parts[0]
        
        # Further split by "Contents" or similar
        if 'Contents' in squads_text:
            squads_text = squads_text.split('Contents', 1)[1]
        
        print(squads_text[:15000])  # Print first 15k chars
