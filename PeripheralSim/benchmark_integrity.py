"""Check the stage-one physical input boundary from the unfiltered event log."""


def stage1_integrity(events: list[dict], *, require_both_devices=False) -> dict:
    keys, buttons = set(), set()
    key_down = key_up = button_down = button_up = 0
    violations = []
    for index, event in enumerate(events):
        if event.get("device") == "keyboard":
            key = event["key_id"]
            if event["down"]:
                if keys - {key}:
                    violations.append(
                        {
                            "event_index": index,
                            "kind": "key_chord",
                            "held": sorted(keys),
                            "new_key": key,
                        }
                    )
                keys.add(key)
                key_down += 1
            else:
                keys.discard(key)
                key_up += 1
        elif event.get("device") == "mouse":
            if event.get("kind") == "button":
                if event["down"]:
                    buttons.add(event["button"])
                    button_down += 1
                else:
                    buttons.discard(event["button"])
                    button_up += 1
            elif (
                event.get("kind") == "move"
                and buttons
                and (event.get("dx") or event.get("dy"))
            ):
                violations.append(
                    {
                        "event_index": index,
                        "kind": "mouse_drag",
                        "held": sorted(buttons),
                    }
                )
    complete = key_down > 0 and key_up > 0 and button_down > 0 and button_up > 0
    return {
        "passed": (complete or not require_both_devices) and not violations and not keys and not buttons,
        "require_both_devices": require_both_devices,
        "keyboard_down_edges": key_down,
        "keyboard_up_edges": key_up,
        "mouse_button_down_edges": button_down,
        "mouse_button_up_edges": button_up,
        "both_devices_used": complete,
        "violations": violations,
        "residual_keys": sorted(keys),
        "residual_mouse_buttons": sorted(buttons),
    }
