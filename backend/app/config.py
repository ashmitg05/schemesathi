"""All configuration comes from env vars (or .env). Nothing secret is hardcoded."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    scrape_limit: int = 50
    scrape_user_agent: str = (
        "SchemeSathi-research-bot/0.1 (academic RAG project; contact via GitHub)"
    )
    scrape_delay_min: float = 1.0
    scrape_delay_max: float = 2.0
    gemini_api_key: str = ""

    # retrieval
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_enabled: bool = True
    rerank_candidates: int = 10  # 30 scored ~3x slower on CPU for near-identical top 5
    rrf_k: int = 60
    fusion_candidates: int = 50
    qdrant_url: str = ""  # empty = embedded Qdrant at data/qdrant (dev, no Docker)
    qdrant_api_key: str = ""

    # generation
    gemini_model: str = "gemini-3.5-flash-lite"
    # optional, tried first when set: Groq's free tier is ~10x faster than Gemini on our prompts
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    # tried when gemini_model fails (e.g. daily quota); Gemma has its own free quota
    gemini_fallback_model: str = "gemma-4-26b-a4b-it"
    openrouter_api_key: str = ""  # optional fallback when Gemini errors / hits quota
    openrouter_model: str = "google/gemma-4-31b-it:free"  # pinned, non-reasoning
    # Cheaper/higher-quota model for drafting eval questions and as the RAGAS judge.
    eval_llm_model: str = "gemini-3.1-flash-lite"
    llm_cache_dir: Path = Path("data/llm_cache")
    top_k: int = 5
    relevance_threshold: float = 0.1  # min reranker score to call the LLM; tuned in eval
    # Notional paid-tier prices (USD per 1M tokens) so cost/query is reported even on free tier.
    price_in_per_m: float = 0.30
    price_out_per_m: float = 2.50

    # api
    cors_origins: str = "http://localhost:3000"  # comma-separated
    rate_limit_per_day: int = 20
    feedback_limit_per_day: int = 30  # votes per IP per day; stops one client filling the store
    max_question_chars: int = 500
    answer_cache_size: int = 512
    warmup: bool = True

    def corpus_dir(self, corpus: str = "sebi") -> Path:
        """SEBI lives at data/ (original layout); other corpora get data/<corpus>/."""
        return self.data_dir if corpus == "sebi" else self.data_dir / corpus

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def metadata_path(self) -> Path:
        return self.data_dir / "metadata.jsonl"


settings = Settings()
