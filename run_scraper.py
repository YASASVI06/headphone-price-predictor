"""
Run only the scraper to get 100 products
"""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.scraper import main

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(" SCRAPING 100 BLUETOOTH HEADPHONES FROM AMAZON INDIA")
    print("=" * 70)
    print("\n⚠️  IMPORTANT NOTES:")
    print("   1. This will open a browser window (don't close it)")
    print("   2. It will scrape exactly 100 products")
    print("   3. May take 10-15 minutes")
    print("   4. Requires good internet connection")
    print("\n" + "=" * 70)
    
    input("\nPress Enter to start scraping...")
    
    # Run the scraper
    asyncio.run(main())
    
    print("\n✅ Scraping complete!")
    print("Next steps:")
    print("1. Run: python -c 'from src.feature_engineering import main; main()'")
    print("2. Run: python -c 'from src.train_model import main; main()'")
    print("3. Run: python src/deploy.py")