"""In-memory live session analytics and feedback tracker."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List


class AnalyticsTracker:
    """Tracks conversation volume, intent/sentiment distributions, escalations, and feedback."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total_messages: int = 0
        self.intent_counts: Counter[str] = Counter()
        self.sentiment_counts: Counter[str] = Counter(
            {"Positive": 0, "Neutral": 0, "Negative": 0}
        )
        self.escalations_triggered: int = 0
        self.out_of_scope_count: int = 0
        self.feedback_positive: int = 0
        self.feedback_negative: int = 0
        self._rated_messages: Dict[str, str] = {}

    def record_turn(
        self,
        intent: str,
        sentiment: str,
        escalation_recommended: bool,
        out_of_scope: bool,
    ) -> None:
        self.total_messages += 1
        self.intent_counts[intent] += 1
        self.sentiment_counts[sentiment] += 1
        if escalation_recommended:
            self.escalations_triggered += 1
        if out_of_scope:
            self.out_of_scope_count += 1

    def record_feedback(self, message_id: str, rating: str) -> bool:
        """Record or update a 'up'/'down' helpfulness rating for a message."""
        if rating not in ("up", "down"):
            return False

        previous = self._rated_messages.get(message_id)
        if previous == rating:
            return True
        if previous == "up":
            self.feedback_positive = max(0, self.feedback_positive - 1)
        elif previous == "down":
            self.feedback_negative = max(0, self.feedback_negative - 1)

        self._rated_messages[message_id] = rating
        if rating == "up":
            self.feedback_positive += 1
        else:
            self.feedback_negative += 1
        return True

    def summary(self, tickets: List[Dict[str, Any]]) -> Dict[str, Any]:
        total_feedback = self.feedback_positive + self.feedback_negative
        helpful_rate = (
            round((self.feedback_positive / total_feedback) * 100, 1)
            if total_feedback > 0
            else None
        )
        return {
            "total_messages": self.total_messages,
            "intent_counts": dict(self.intent_counts.most_common()),
            "sentiment_counts": dict(self.sentiment_counts),
            "escalations_triggered": self.escalations_triggered,
            "out_of_scope_count": self.out_of_scope_count,
            "feedback": {
                "positive": self.feedback_positive,
                "negative": self.feedback_negative,
                "helpful_rate_percent": helpful_rate,
            },
            "tickets_count": len(tickets),
            "recent_tickets": tickets[:10],
        }
