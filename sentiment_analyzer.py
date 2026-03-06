from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class SentimentAnalyzer:
    """
    Lightweight sentiment + manipulation signal detector using VADER.
    Safe for notebooks, no GPU, no training required.
    """

    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()

    def analyze_sentiment(self, text: str):
        scores = self.vader.polarity_scores(text)

        return {
            "compound": scores["compound"],   # -1 → +1
            "positive": scores["pos"],
            "negative": scores["neg"],
            "neutral": scores["neu"],
        }

    def analyze_sentiment_intensity(self, text: str):
        compound = self.vader.polarity_scores(text)["compound"]

        if compound >= 0.6:
            intensity = "very_positive"
        elif compound >= 0.05:
            intensity = "positive"
        elif compound <= -0.6:
            intensity = "very_negative"
        elif compound <= -0.05:
            intensity = "negative"
        else:
            intensity = "neutral"

        return {
            "intensity": intensity,
            "compound_score": compound,
        }

    def detect_sentiment_manipulation(self, text: str):
        scores = self.analyze_sentiment(text)

        is_extreme = abs(scores["compound"]) >= 0.7
        is_mixed = scores["positive"] > 0.3 and scores["negative"] > 0.3
        low_neutral = scores["neutral"] < 0.15

        manipulation_likelihood = 0
        if is_extreme:
            manipulation_likelihood += 40
        if is_mixed:
            manipulation_likelihood += 35
        if low_neutral:
            manipulation_likelihood += 25

        return {
            "is_manipulative": manipulation_likelihood >= 50,
            "manipulation_likelihood": min(manipulation_likelihood, 100),
            "is_extreme": is_extreme,
            "is_mixed": is_mixed,
            **scores,
        }