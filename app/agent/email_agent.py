import logging
from typing import List
from openai import OpenAI

logger = logging.getLogger(__name__)


class Introduction:
    def __init__(self, greeting: str, introduction: str):
        self.greeting = greeting
        self.introduction = introduction


class Conclusion:
    def __init__(self, conclusion: str):
        self.conclusion = conclusion


class EmailDigestResponse:
    def __init__(self, introduction, articles, conclusion):
        self.introduction = introduction
        self.articles = articles
        self.conclusion = conclusion


class EmailAgent:
    def __init__(self, user_profile):
        self.user_profile = user_profile
        self.client = OpenAI()

    def rank_articles(self, digests: List[dict]) -> List[dict]:
        if not digests:
            return []

        # OPTIONAL ranking (will fail safely if quota exceeded)
        prompt = "Rank these AI news articles by importance:\n\n"
        for i, d in enumerate(digests, 1):
            prompt += f"{i}. {d.get('title', '')}\n"

        response = self.client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
        )

        if not response or not response.output_text:
            return []

        return digests

    def generate_email_digest(self, digests: List[dict], top_n: int = 10):
        try:
            ranked_articles = self.rank_articles(digests)
        except Exception as e:
            logger.warning(f"Ranking failed, using unranked digests. Reason: {e}")
            ranked_articles = digests

        ranked_articles = ranked_articles[:top_n]

        intro = Introduction(
            greeting=f"Hello {self.user_profile.get('name', 'there')},",
            introduction="Here is your daily AI news digest.",
        )

        conclusion = Conclusion(conclusion="Thanks for reading. Have a great day!")

        return EmailDigestResponse(
            introduction=intro, articles=ranked_articles, conclusion=conclusion
        )
