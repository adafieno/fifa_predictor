"""
World Bank API connector - fetches socioeconomic indicators
Collects: GDP per capita, population by country
"""

from datetime import datetime
from typing import Dict, List

import httpx
import pandas as pd

from connectors.base_connector import BaseConnector


class WorldBankConnector(BaseConnector):
    """Fetch socioeconomic data from World Bank API"""
    
    BASE_URL = "https://api.worldbank.org/v2"
    
    # ISO country codes for WC2026 QUALIFIED teams (verified from FIFA/Wikipedia June 2026)
    # Note: England and Scotland both use 'GBR' (UK) for World Bank data
    COUNTRY_CODES = {
        # CONCACAF (6: 3 hosts + 3 qualified)
        'USA': 'United States', 'MEX': 'Mexico', 'CAN': 'Canada',
        'CUW': 'Curacao', 'HTI': 'Haiti', 'PAN': 'Panama',
        # CONMEBOL (6 qualified)
        'ARG': 'Argentina', 'BRA': 'Brazil', 'COL': 'Colombia',
        'ECU': 'Ecuador', 'PRY': 'Paraguay', 'URY': 'Uruguay',
        # UEFA (16 qualified - England & Scotland share GBR data)
        'GBR_ENG': 'England', 'GBR_SCO': 'Scotland',
        'AUT': 'Austria', 'BEL': 'Belgium', 'BIH': 'Bosnia and Herzegovina',
        'HRV': 'Croatia', 'CZE': 'Czech Republic', 'FRA': 'France',
        'DEU': 'Germany', 'NLD': 'Netherlands', 'NOR': 'Norway',
        'PRT': 'Portugal', 'ESP': 'Spain', 'SWE': 'Sweden',
        'CHE': 'Switzerland', 'TUR': 'Turkey',
        # AFC (9 qualified)
        'AUS': 'Australia', 'IRN': 'Iran', 'IRQ': 'Iraq',
        'JPN': 'Japan', 'JOR': 'Jordan', 'QAT': 'Qatar',
        'SAU': 'Saudi Arabia', 'KOR': 'South Korea', 'UZB': 'Uzbekistan',
        # CAF (10 qualified)
        'DZA': 'Algeria', 'CPV': 'Cape Verde', 'COD': 'DR Congo',
        'EGY': 'Egypt', 'GHA': 'Ghana', 'CIV': 'Ivory Coast',
        'MAR': 'Morocco', 'SEN': 'Senegal', 'ZAF': 'South Africa',
        'TUN': 'Tunisia',
        # OFC (1 qualified)
        'NZL': 'New Zealand',
    }
    
    def __init__(self):
        super().__init__(
            name="worldbank_connector",
            bronze_path="data/bronze/worldbank"
        )
        self.client = httpx.Client(timeout=30.0)
    
    def fetch_indicator(self, country_code: str, indicator: str, 
                       year: int = 2024) -> Dict:
        """Fetch a specific indicator for a country"""
        try:
            # World Bank API format - try multiple years if data not available
            years_to_try = [year, year-1, year-2]
            
            for try_year in years_to_try:
                url = f"{self.BASE_URL}/country/{country_code}/indicator/{indicator}"
                params = {
                    'date': try_year,
                    'format': 'json',
                    'per_page': 1
                }
                
                response = self.client.get(url, params=params)
                response.raise_for_status()
                
                data = response.json()
                
                # World Bank returns [metadata, data]
                if len(data) > 1 and data[1] and data[1][0]['value'] is not None:
                    return {
                        'country_code': country_code,
                        'indicator': indicator,
                        'year': try_year,
                        'value': data[1][0]['value']
                    }
            
            self.logger.warning(f"No data for {country_code} - {indicator} (tried {years_to_try})")
            return None
                
        except Exception as e:
            self.logger.error(f"Failed to fetch {indicator} for {country_code}: {e}")
            return None
    
    def fetch_data(self) -> int:
        """Fetch GDP and population for all WC2026 countries"""
        self.logger.info("Fetching socioeconomic data from World Bank...")
        
        indicators = {
            'NY.GDP.PCAP.CD': 'gdp_per_capita',  # GDP per capita (current US$)
            'SP.POP.TOTL': 'population',          # Total population
        }
        
        all_data = []
        
        # Map England/Scotland to GBR for World Bank API (both are part of UK)
        for country_code, country_name in self.COUNTRY_CODES.items():
            api_code = 'GBR' if country_code in ['GBR_ENG', 'GBR_SCO'] else country_code
            
            country_data = {
                'country_code': country_code,
                'country_name': country_name,
                'year': 2024  # Will use latest available
            }
            
            for indicator_code, indicator_name in indicators.items():
                result = self.retry_on_failure(
                    lambda ic=indicator_code, ac=api_code: self.fetch_indicator(ac, ic, 2024),
                    max_retries=2,
                    delay=3
                )
                
                if result:
                    country_data[indicator_name] = result['value']
                else:
                    country_data[indicator_name] = None
            
            country_data['scraped_at'] = datetime.now()
            all_data.append(country_data)
        
        # Convert to DataFrame
        df = pd.DataFrame(all_data)
        
        # Save to bronze layer
        filename = f"socioeconomic_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
        self.save_to_parquet(df, filename)
        
        self.logger.info(f"Collected data for {len(all_data)} countries")
        
        return len(all_data)
    
    def __del__(self):
        """Clean up HTTP client"""
        if hasattr(self, 'client'):
            self.client.close()


def main():
    """Run World Bank connector standalone"""
    connector = WorldBankConnector()
    connector.run()


if __name__ == "__main__":
    main()
