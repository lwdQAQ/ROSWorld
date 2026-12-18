from __future__ import annotations

import json
import re
import sys
from typing import Any

SYSTEM_PROMPT_TEMPLATE = """\
You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn begins with the current value of every such quantity, grouped by part, followed by the camera images:

{"<part>": {"<quantity>": <value>, ...}, ...}

Lengths are in centimeters and angles in radians; any other quantity is a plain number. Nothing beyond these names is given about what each quantity corresponds to.

## ACTION

The action changes the listed quantities by these amounts:

{"<part>": {"<quantity>": <change>, ...}, ...}

Write the change of every quantity; 0 leaves a quantity as it is.

## EXECUTION

The action ends once every target is reached and the robot is at rest. If something keeps a target from being reached, the robot stops there and the action ends. Either way, you then receive the next observation.

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the action, and nothing after it:

```json
<action>
```

{environment}## TASK

{instruction}"""

REMINDER = (
    "The current camera frames follow. "
    "End your response with one json block containing the next action."
)


class NoActionBlockError(ValueError):
    pass


class InvalidActionError(ValueError):
    pass


class JsonBlockProtocol:
    JSON_BLOCK_PATTERN = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)

    @staticmethod
    def system_prompt(
        environment: str,
        instruction: str,
        template: str = SYSTEM_PROMPT_TEMPLATE,
    ) -> str:
        section = f"## ENVIRONMENT\n\n{environment.strip()}\n\n" if environment and environment.strip() else ""
        return template.replace("{environment}", section).replace("{instruction}", instruction)

    @staticmethod
    def turn_text(
        state: dict[str, dict[str, float]] | None,
        reminder: str = REMINDER,
        *,
        event_notes: list[str] | None = None,
    ) -> str:
        base = json.dumps(state) + "\n\n" + reminder
        if event_notes:
            notes = "\n".join(f"[EVENT] {note}" for note in event_notes)
            return f"{notes}\n\n{base}"
        return base

    @classmethod
    def extract_action(
        cls,
        text: str,
        schema: dict[str, tuple[str, ...]],
        *,
        think_end: str | None = "</think>",
    ) -> dict[str, dict[str, float]]:
        answer = text.rpartition(think_end)[2] if (think_end and think_end in text) else text
        blocks = cls.JSON_BLOCK_PATTERN.findall(answer)
        if not blocks:
            raise NoActionBlockError("no ```json block found")

        raw_block = blocks[-1]
        try:
            action = json.loads(raw_block)
        except json.JSONDecodeError as exc:
            raise NoActionBlockError(
                f"the ```json block is not valid JSON ({exc.msg} at line {exc.lineno})"
            ) from None

        cls.check_action(action, schema)
        return action

    @staticmethod
    def check_action(action: Any, schema: dict[str, tuple[str, ...]]) -> None:
        if not isinstance(action, dict) or set(action) != set(schema):
            raise InvalidActionError(
                f"the json block must map exactly the parts {', '.join(schema)} to their quantities"
            )

        for part, quantities in action.items():
            if not isinstance(quantities, dict) or set(quantities) != set(schema[part]):
                raise InvalidActionError(
                    f"{part!r} must give exactly its quantities {', '.join(schema[part])}"
                )
            for name, value in quantities.items():
                if type(value) not in (int, float) or not abs(value) <= sys.float_info.max:
                    raise InvalidActionError(f"{part}.{name} must be a finite number")
