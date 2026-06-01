from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    openai_api_key: str
    openai_model: str = "gpt-4o"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_persist_dir: str = "./chroma_db"
    policies_dir: str = "./data/policies"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    chroma_collection_name: str = "hr_policies"


settings = Settings()
