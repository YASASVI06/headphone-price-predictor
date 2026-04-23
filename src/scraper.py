import requests
from bs4 import BeautifulSoup
import re
import csv
import time
import random
from datetime import datetime

def scrape_headphones():
    """Simple working scraper - no browser needed"""
    
    products = []
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    
    for page in range(1, 6):
        url = f"https://www.amazon.in/s?k=bluetooth+headphones&page={page}"
        
        try:
            response = requests.get(url, headers=headers, timeout=30)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find product cards
            cards = soup.find_all('div', {'data-component-type': 's-search-result'})
            
            for card in cards:
                # Get title
                title_elem = card.find('h2')
                if not title_elem:
                    continue
                title = title_elem.get_text(strip=True)
                
                # Get price
                price_elem = card.find('span', class_='a-price-whole')
                if not price_elem:
                    continue
                price = float(price_elem.get_text(strip=True).replace(',', ''))
                
                if price < 100:
                    continue
                
                # Get brand
                brand = 'Other'
                for b in ['Sony', 'boAt', 'Noise', 'JBL', 'Apple']:
                    if b.lower() in title.lower():
                        brand = b
                        break
                
                products.append({
                    'title': title,
                    'brand': brand,
                    'price': price,
                    'rating': None
                })
                
                if len(products) >= 100:
                    break
            
            time.sleep(random.uniform(1, 2))
            
        except:
            continue
        
        if len(products) >= 100:
            break
    
    # Save to CSV
    with open('data/headphones_100.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['title', 'brand', 'price', 'rating'])
        writer.writeheader()
        writer.writerows(products)
    
    print(f"Scraped {len(products)} products")
    return products

if __name__ == "__main__":
    scrape_headphones()