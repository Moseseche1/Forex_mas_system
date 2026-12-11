"""Validated application settings. Live execution is disabled by default."""
import os
from dotenv import load_dotenv

load_dotenv()

def _bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}

class Settings:
    REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
    MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/forex_mas")
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development").lower()
    UPDATE_INTERVAL = max(5, int(os.getenv("UPDATE_INTERVAL", "30")))
    TOTAL_AGENTS = max(1, min(50, int(os.getenv("TOTAL_AGENTS", "7"))))
    RISK_PER_TRADE = float(os.getenv("RISK_PER_TRADE", "0.01"))
    PAPER_LEDGER_PATH = os.getenv("PAPER_LEDGER_PATH", ".data/olympus_paper.sqlite3")
    MAX_DRAWDOWN = float(os.getenv("MAX_DRAWDOWN", "0.03"))
    MAX_DAILY_DRAWDOWN = float(os.getenv("MAX_DAILY_DRAWDOWN", "0.03"))
    MAX_WEEKLY_DRAWDOWN = float(os.getenv("MAX_WEEKLY_DRAWDOWN", "0.05"))
    MAX_OPEN_RISK = float(os.getenv("MAX_OPEN_RISK", "0.03"))
    MAX_SPREAD_PIPS = float(os.getenv("MAX_SPREAD_PIPS", "3.0"))
    MT5_READ_ONLY_ENABLED = _bool("MT5_READ_ONLY_ENABLED", False)
    OLYMPUS_PORTFOLIO_DB = os.getenv("OLYMPUS_PORTFOLIO_DB", "data/portfolio.sqlite3")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    TRADING_MODE = os.getenv("TRADING_MODE", "paper").lower()
    ALLOW_LIVE_TRADING = _bool("ALLOW_LIVE_TRADING", False)
    KILL_SWITCH_TOKEN = os.getenv("KILL_SWITCH_TOKEN", "")
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "")
    ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "")
    OANDA_API_KEY = os.getenv("OANDA_API_KEY", "")
    OANDA_ACCOUNT_ID = os.getenv("OANDA_ACCOUNT_ID", "")
    OANDA_API_URL = os.getenv("OANDA_API_URL", "https://api-fxpractice.oanda.com").rstrip("/")
    FX_SYMBOLS = os.getenv("FX_SYMBOLS", "EURUSD,GBPUSD,USDJPY").split(",")

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

settings = Settings()


def validate_runtime_config() -> dict:
    """Validate non-negotiable safety settings before the API starts."""
    errors, warnings = [], []
    if settings.ALLOW_LIVE_TRADING:
        errors.append("ALLOW_LIVE_TRADING must remain false in this research build")
    if settings.TRADING_MODE not in {"paper", "research"}:
        errors.append("TRADING_MODE must be paper or research")
    if not 0 < settings.RISK_PER_TRADE <= 0.01:
        errors.append("RISK_PER_TRADE must be greater than zero and no more than 1%")
    if not 0 < settings.MAX_DRAWDOWN <= 0.03:
        errors.append("MAX_DRAWDOWN must be greater than zero and no more than 3%")
    if not 0 < settings.MAX_DAILY_DRAWDOWN <= 0.03:
        errors.append("MAX_DAILY_DRAWDOWN must not exceed 3%")
    if not 0 < settings.MAX_WEEKLY_DRAWDOWN <= 0.05:
        errors.append("MAX_WEEKLY_DRAWDOWN must not exceed 5%")
    if not 0 < settings.MAX_OPEN_RISK <= 0.03:
        errors.append("MAX_OPEN_RISK must not exceed 3%")
    if not 0 < settings.MAX_SPREAD_PIPS <= 3.0:
        errors.append("MAX_SPREAD_PIPS must be positive and no more than 3 pips")
    if not settings.OANDA_API_URL.startswith("https://"):
        errors.append("OANDA_API_URL must use HTTPS")
    token = settings.KILL_SWITCH_TOKEN
    if settings.is_production and (len(token) < 32 or token.lower().startswith("replace-with")):
        errors.append("Production requires a unique KILL_SWITCH_TOKEN of at least 32 characters")
    elif token and (len(token) < 32 or token.lower().startswith("replace-with")):
        errors.append("Configured KILL_SWITCH_TOKEN must be unique and at least 32 characters")
    if not settings.OANDA_API_KEY or not settings.OANDA_ACCOUNT_ID:
        warnings.append("OANDA read-only market data is not configured")
    return {"valid": not errors, "errors": errors, "warnings": warnings, "live_execution_enabled": False}
