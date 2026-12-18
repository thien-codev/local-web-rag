
import asyncio

from dotenv import load_dotenv

from app.research.providers.search.tavily_provider import (
    TavilyProvider,
)
from app.research.schemas.research_result import SearchRequest


async def main():
    load_dotenv()

    provider = TavilyProvider()

    request = SearchRequest(
        query="Latest Swift concurrency documentation",
        max_results=5,
        search_depth="advanced",
        include_domains=[
            "swift.org",
            "developer.apple.com",
        ],
    )

    result = await provider.search(request)

    print(f"\nProvider: {result.provider}")
    print(f"Query: {result.query}")
    print(f"Found: {len(result.sources)} sources\n")

    for index, source in enumerate(result.sources, 1):
        print(f"[{index}] {source.title}")
        print(f"URL: {source.url}")
        print(f"Score: {source.score}")
        print(f"Content: {source.content}")
        print("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
