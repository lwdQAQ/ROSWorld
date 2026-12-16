"""Official OSWorld task outcomes; physical-input diagnostics are not score gates."""


def task_outcome(*, score_before, score_after, execution_completed,
                 isaac_exit_code, input_delivery_verified):
    valid = (execution_completed is True and isaac_exit_code == 0
             and input_delivery_verified is True)
    success = score_after >= 1 and score_before < 1
    return {
        'passed': valid and success,
        'task_success': success,
        'valid_trial': valid,
        'input_integrity_policy': 'diagnostic_only',
    }
