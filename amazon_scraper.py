import asyncio
import pandas as pd
from playwright.async_api import async_playwright
import re

# Expanded field list based on your photo and requirements
REQUIRED_FIELDS = [
    "Product Name", "Brand", "Price", "Discount", "Rating", 
    "Review Count", "Sensitivity", "Color", "Weight", 
    "Form Factor", "Water Resistance Level", "Material",
    "Battery Life", "Avg Battery Life", "Ear Placement", "Noise Control", "Connectivity"
]

async def get_product_details(page, url):
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=60000)
        await asyncio.sleep(1.5) # Minimum wait for dynamic grids
        
        item = {field: "N/A" for field in REQUIRED_FIELDS}
        item["URL"] = url

        # 1. Scraping the "Product Overview" Grid (The items in your photo)
        # This targets the specific div where 'Ear Placement', 'Battery', etc., are listed
        overview_rows = await page.locator("xpath=//div[@id='productOverview_feature_div']//tr").all()
        for row in overview_rows:
            try:
                label = (await row.locator("xpath=./td[1]").inner_text()).strip().lower()
                value = (await row.locator("xpath=./td[2]").inner_text()).strip()
                
                if "brand" in label: item["Brand"] = value
                elif "color" in label or "colour" in label: item["Color"] = value
                elif "ear placement" in label: item["Ear Placement"] = value
                elif "form factor" in label: item["Form Factor"] = value
                elif "noise control" in label: item["Noise Control"] = value
                elif "material" in label: item["Material"] = value
            except: continue

        # 2. Scraping the Technical Details Table (For Weight, Battery Life, etc.)
        tech_rows = await page.locator("xpath=//div[@id='productDetails_techSpec_section_1']//tr | //div[contains(@id, 'expander')]//tr").all()
        for row in tech_rows:
            try:
                label = (await row.locator("xpath=./th").inner_text()).strip().lower()
                value = (await row.locator("xpath=./td").inner_text()).strip()

                if "weight" in label: item["Weight"] = value
                elif "water" in label: item["Water Resistance Level"] = value
                elif "sensitivity" in label or "db" in label: item["Sensitivity"] = value
                elif "battery" in label:
                    if "avg" in label: item["Avg Battery Life"] = value
                    else: item["Battery Life"] = value
                elif "connectivity" in label: item["Connectivity"] = value
            except: continue

        # 3. Basic Info (Name, Price, Ratings)
        try:
            item["Product Name"] = (await page.locator("xpath=//span[@id='productTitle']").inner_text()).strip()
            item["Price"] = (await page.locator("xpath=//span[contains(@class, 'a-price-whole')]").first.inner_text()).replace("\n", "")
            
            discount = await page.locator("xpath=//span[contains(@class, 'savingsPercentage')]").first.inner_text()
            item["Discount"] = discount.strip() if discount else "0%"
            
            rating = await page.locator("xpath=//i[contains(@class, 'a-star-')]//span").first.inner_text()
            item["Rating"] = rating.split(" ")[0]
            
            reviews = await page.locator("xpath=//span[@id='acrCustomerReviewText']").first.inner_text()
            item["Review Count"] = reviews.split(" ")[0].replace(",", "")
        except: pass

        return item
    except:
        return None

async def main():
    async with async_playwright() as p:
        print("🚀 Starting Mega Scraper (Target: 300 items)...")
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context()
        page = await context.new_page()

        product_links = []
        page_num = 1

        # Phase 1: Collect 300 Links
        while len(product_links) < 300:
            print(f"🔎 Scanning Search Page {page_num}...")
            await page.goto(f"https://www.amazon.in/s?k=wireless+bluetooth+headphones&page={page_num}")
            
            # BROAD XPATH for result containers
            links = await page.locator("xpath=//div[contains(@data-component-type, 's-search-result')]//a[contains(@href, '/dp/')]").evaluate_all("list => list.map(a => a.href)")
            
            for l in links:
                clean_url = l.split("/ref=")[0]
                if "/slredirect/" not in clean_url and clean_url not in product_links:
                    product_links.append(clean_url)
            
            print(f"✅ Unique links found: {len(product_links)}/300")
            if page_num > 25: break # Safety break
            page_num += 1
            await asyncio.sleep(1)

        # Phase 2: Detailed Scrape
        final_data = []
        for i, link in enumerate(product_links[:300]):
            print(f"[{i+1}/300] Scraping: {link.split('/dp/')[1][:10]}...")
            data = await get_product_details(page, link)
            if data:
                final_data.append(data)
            
            # Save progress every 10 items to prevent data loss
            if (i+1) % 10 == 0:
                pd.DataFrame(final_data).to_csv("headphone_300_details.csv", index=False)

        # Final Export
        df = pd.DataFrame(final_data)
        df.to_csv("headphone_300_details.csv", index=False)
        print(f"\n✅ COMPLETE! 300 items processed. Saved to 'headphone_300_details.csv'.")
        await browser.close()

if _name_ == "_main_":
    asyncio.run(main())