from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Paperless-ngx
    paperless_url: str = "http://localhost:8000"
    paperless_token: str = ""

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""

    # Ollama
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    chat_model: str = "llama3.2"
    vision_model: str = "llama3.2-vision"
    embed_dimensions: int = 768  # nomic-embed-text produces 768-dim vectors

    # Vision OCR
    ocr_enabled: bool = False          # Set to true to enable vision-model OCR
    ocr_max_pages: int = 20            # Max pages to OCR per document
    ocr_dpi: int = 150                 # Render DPI for PDF→image conversion
    ocr_min_quality_gain: float = 0.05 # Min score improvement to prefer OCR over Paperless

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Retrieval
    top_k_chunks: int = 10

    # API Server
    api_host: str = "0.0.0.0"
    api_port: int = 8080


settings = Settings()
