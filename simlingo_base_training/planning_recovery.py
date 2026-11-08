"""Bounded per-frame recovery; never fabricate a teacher target."""


def recover_plan(generate, valid, initial=None, attempts=3, clear_oom=None):
    history = []
    result = initial
    if initial is not None and valid(initial):
        return initial, history
    for attempt in range(attempts):
        if attempt == 0 and initial is not None:
            history.append({"attempt": 0, "valid": False, "text": initial.get("planning_text", ""), "reused": True})
            continue
        try:
            result = generate(attempt)
        except ValueError as exc:
            history.append({"attempt": attempt, "valid": False, "error": str(exc)})
            continue
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if clear_oom is not None:
                clear_oom()
            history.append({"attempt": attempt, "valid": False, "error": str(exc)})
            continue
        ok = valid(result)
        history.append({"attempt": attempt, "valid": ok, "text": result.get("planning_text", "")})
        if ok:
            return result, history
    return result, history
