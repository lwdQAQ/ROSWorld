"""Count completed model responses separately from unbounded transport retries."""

from dataclasses import dataclass

MAX_MODEL_STEPS = 500


def validate_step_limit(value: int) -> int:
    if type(value) is not int or not 1 <= value <= MAX_MODEL_STEPS:
        raise ValueError(f"Model step limit must be between 1 and {MAX_MODEL_STEPS}")
    return value


@dataclass
class PolicyBudget:
    maximum_steps: int
    steps: int = 0
    attempts: int = 0
    transport_errors: int = 0
    consecutive_transport_errors: int = 0

    def __post_init__(self):
        validate_step_limit(self.maximum_steps)

    @property
    def exhausted(self):
        return self.steps >= self.maximum_steps

    def begin_attempt(self):
        if self.exhausted:
            raise RuntimeError("Model response budget exhausted")
        index = self.attempts
        self.attempts += 1
        return index

    def completed_response(self):
        if self.exhausted:
            raise RuntimeError("Model response budget exhausted")
        self.steps += 1
        self.consecutive_transport_errors = 0

    def transport_failed(self):
        self.transport_errors += 1
        self.consecutive_transport_errors += 1
        # Backoff is bounded; the number of retries is not.
        return min(60.0, 15.0 * 2 ** min(self.consecutive_transport_errors - 1, 2))
