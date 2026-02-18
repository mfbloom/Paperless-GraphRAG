"""
Script to initialize Neo4j schema (constraints + vector index).
Run once before indexing: uv run graphrag-setup
"""
import sys

from graphrag.neo4j_client import setup_schema, close_driver


def main() -> None:
    try:
        print("Setting up Neo4j schema...")
        setup_schema()
        print("Done.")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        close_driver()


if __name__ == "__main__":
    main()
