"""
Base connector class with common functionality for all data sources
"""

import os
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional
import time
from abc import ABC, abstractmethod

import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO').upper()
LOGS_PATH = Path(os.getenv('LOGS_PATH', 'logs'))
LOGS_PATH.mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_PATH / 'connectors.log'),
        logging.StreamHandler()
    ]
)


class BaseConnector(ABC):
    """Base class for all data connectors"""
    
    def __init__(self, name: str, bronze_path: str):
        self.name = name
        bronze_root = Path(os.getenv('BRONZE_DATA_PATH', 'data/bronze'))
        bronze_leaf = Path(bronze_path).name
        self.bronze_path = bronze_root / bronze_leaf
        self.bronze_path.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(f"connector.{name}")
        self.db_path = Path(os.getenv('SQLITE_DB_PATH', 'data/wc2026.db'))
        
    def log_pipeline_run(self, status: str, rows_processed: int = 0, 
                        error_message: Optional[str] = None):
        """Log pipeline run to metadata table"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO pipeline_metadata 
                (pipeline_name, status, start_time, end_time, rows_processed, error_message)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                self.name,
                status,
                datetime.now(),
                datetime.now(),
                rows_processed,
                error_message
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            self.logger.error(f"Failed to log pipeline run: {e}")
    
    def save_to_parquet(self, df: pd.DataFrame, filename: str):
        """Save DataFrame to Parquet in bronze layer"""
        filepath = self.bronze_path / filename
        df.to_parquet(filepath, index=False, compression='snappy')
        self.logger.info(f"Saved {len(df)} rows to {filepath}")
        return filepath
    
    def retry_on_failure(self, func, max_retries: int = 3, delay: int = 5):
        """Retry a function on failure with exponential backoff"""
        for attempt in range(max_retries):
            try:
                return func()
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                wait_time = delay * (2 ** attempt)
                self.logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
    
    @abstractmethod
    def fetch_data(self):
        """Fetch data from source - must be implemented by subclasses"""
        pass
    
    def run(self):
        """Main execution method"""
        self.logger.info(f"Starting {self.name} connector...")
        start_time = datetime.now()
        
        try:
            # Fetch and save data
            rows_processed = self.fetch_data()
            
            # Log success
            duration = (datetime.now() - start_time).total_seconds()
            self.logger.info(f"[SUCCESS] {self.name} completed successfully in {duration:.2f}s")
            self.log_pipeline_run('success', rows_processed)
            
            return rows_processed
            
        except Exception as e:
            self.logger.error(f"[FAILED] {self.name} failed: {e}", exc_info=True)
            self.log_pipeline_run('failed', error_message=str(e))
            raise
