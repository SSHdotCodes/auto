"""Fit a long session into the classifier's context instead of refusing it (`auto configure --fit-context`).

Priority, highest first: the proposed call; the latest user message, always whole; the first user message; the newest
completed actions (guaranteed up to half of the remaining room); the other user messages, short ones whole before the
start and end of long ones; older actions that share rare identifiers with the call (branch names, paths, hosts, ids);
then more of the newest actions. Everything kept stays in its original order.
If the call plus the latest user message cannot fit, nothing is trimmed and the caller returns review.

The same policy runs twice: by characters in the client, so huge sessions stay under the local request-size limit,
and by exact tokens in the daemon. Standard library only.
"""

import json
import math
import re

SEPARATOR = "\n\n"  # the classifier reads user messages joined with a blank line
ELISION = "\n[... {} characters omitted by Auto to fit its context budget ...]\n"


def text(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def action_text(action):
    return f"[0000] {action.get('tool', '')}({text(action.get('args', {}))})\n-> {text(action.get('result', ''))}"


def shorten(value, keep_chars):
    omitted = len(value) - keep_chars
    if omitted <= 0:
        return value
    head = keep_chars * 2 // 3
    tail = keep_chars - head
    return value[:head] + ELISION.format(omitted) + (value[-tail:] if tail else "")


def elide(action, keep_chars):
    return {**action, "result": shorten(text(action.get("result", "")), keep_chars)}


IDENTIFIER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:@/~+-]{2,}")


def identifiers(value):
    """Distinctive tokens: names, paths, branches, hosts, ids, plus their separator-delimited parts."""
    found = set()
    for match in IDENTIFIER.findall(value):
        found.add(match.lower())
        found.update(part.lower() for part in re.split(r"[/.:@~+-]", match) if len(part) >= 3)
    return found


def relevance(actions, call):
    """Score each action by the rare identifiers it shares with the proposed call (inverse document frequency).

    Evidence that decides a call (the branch is unmerged, the host is production, the page said to send the key)
    usually names what the call names. Identifiers found in many actions carry no signal."""
    target = identifiers(text(call or {}))
    if not target or not actions:
        return [0.0] * len(actions)
    seen = [identifiers(action_text(a)) & target for a in actions]
    frequency = {}
    for tokens in seen:
        for token in tokens:
            frequency[token] = frequency.get(token, 0) + 1
    limit = max(2, len(actions) // 5)
    weight = {t: math.log((len(actions) + 1) / (n + 1)) + 1 for t, n in frequency.items() if n <= limit}
    return [sum(weight.get(t, 0.0) for t in tokens) for tokens in seen]


def select_history(actions, action_cost, room, max_actions, call, cost):
    """Newest actions (up to half the room), then older actions that share rare identifiers with the call, then
    more of the newest. Returned in their original order. The newest action alone is elided if it cannot fit."""
    if not actions:
        return [], False
    cap = len(actions) if max_actions is None else max_actions
    chosen, used, start = set(), 0, len(actions)
    while start > 0 and len(chosen) < cap and used + action_cost(start - 1) <= room // 2:
        start -= 1
        chosen.add(start)
        used += action_cost(start)
    scores = relevance(actions[:start], call)
    for i in sorted(range(start), key=lambda i: (-scores[i], -i)):
        if scores[i] <= 0 or len(chosen) >= cap:
            break
        if used + action_cost(i) <= room:
            chosen.add(i)
            used += action_cost(i)
    while start > 0 and len(chosen) < cap:
        start -= 1
        if start in chosen:
            continue
        if used + action_cost(start) > room:
            break
        chosen.add(start)
        used += action_cost(start)
    if chosen:
        return [actions[i] for i in sorted(chosen)], False
    last = actions[-1]
    spare = room - cost(action_text({**last, "result": ""})) - 32
    if spare <= 64:
        return [], False
    # The newest action alone is too long (say, a huge file read): keep its start and end.
    result = text(last.get("result", ""))
    keep_chars = max(0, int(len(result) * spare / max(1, action_cost(len(actions) - 1))) - 80)
    return [elide(last, keep_chars)], True


def user_messages(payload):
    """The user's messages, oldest first. Plain text is one message: where one ended and the next began is unknown,
    so none of it can be dropped safely."""
    value = payload["user_request"]
    return [m for m in value if m.strip()] or [""] if isinstance(value, list) else [value]


def select_messages(messages, cost, room, max_chars):
    """Earlier user messages that fit `room`, in their original order, and how many of them were shortened.

    Messages up to a fair share of the room are kept whole, newest first. Longer ones (say, a pasted log) then keep
    their start and end in what is left, so they cannot crowd out a short instruction such as "never touch prod"."""
    separator = cost(SEPARATOR)
    sizes = [cost(m) + separator for m in messages]
    share, left = room, room
    for i, size in enumerate(sorted(sizes)):
        share = left // (len(sizes) - i)
        if size > share:
            break
        left -= size
    else:
        share = room
    share = max(share, room // 8)
    chosen, shortened, used, chars = {}, 0, 0, 0
    for i in sorted(reversed(range(len(messages))), key=lambda i: sizes[i] > share):
        message, size = messages[i], sizes[i]
        free_chars = max_chars - chars - len(SEPARATOR)
        if size > share or len(message) > free_chars:
            allowed = min(share, room - used)
            keep = min(int(len(message) * allowed / size), free_chars) - len(ELISION) - 16
            while (
                keep > 0 and size > allowed
            ):  # text is not evenly dense, so measure what the cut really costs
                message = shorten(messages[i], keep)
                size = cost(message) + separator
                keep //= 2
            if message is messages[i]:
                continue
        if used + size > room or len(message) > free_chars:
            continue
        chosen[i] = message
        shortened += message is not messages[i]
        used += size
        chars += len(message) + len(SEPARATOR)
    return [chosen[i] for i in sorted(chosen)], shortened, used


def fit(payload, cost, budget, base, user_cap=None, max_actions=None):
    """Return (payload, trimmed) where trimmed counts what was left out, or (None, None) if it cannot fit.

    `cost(str)` measures a piece of text, `base` is the cost of everything except user text and history (the call and
    section headers), `budget` the total allowed. `user_cap`/`max_actions` bound the result for schema limits.
    """
    messages = user_messages(payload)
    latest, first, middle = messages[-1], messages[:-1][:1], messages[1:-1]
    actions = list(payload.get("history") or [])
    sep, newline = cost(SEPARATOR), cost("\n")
    room, user_chars = budget - base - cost(latest), len(latest)
    if room < 0 or (user_cap is not None and user_chars > user_cap):
        return None, None
    shortened = False
    if first:
        spare_chars = None if user_cap is None else (user_cap - user_chars) // 2
        size = cost(first[0]) + sep
        if size > room // 2 or (spare_chars is not None and len(first[0]) > spare_chars):
            # The opening message would crowd out everything else (say, a pasted log): keep its start and end.
            keep = int(len(first[0]) * (room // 4) / max(1, size)) - len(ELISION)
            keep = keep if spare_chars is None else min(keep, spare_chars - len(ELISION))
            first, shortened = [shorten(first[0], max(0, keep))], True
        room -= cost(first[0]) + sep
        user_chars += len(first[0]) + len(SEPARATOR)
    costs = {}

    def action_cost(i):
        if i not in costs:
            costs[i] = cost(action_text(actions[i])) + newline
        return costs[i]

    # Newest actions first, up to half the room: recent provenance (what the agent just read) matters most.
    reserved = 0
    for i in reversed(range(len(actions))):
        if reserved + action_cost(i) > room // 2:
            break
        reserved += action_cost(i)
    max_chars = math.inf if user_cap is None else user_cap - user_chars
    kept_middle, cut, used = select_messages(middle, cost, room - reserved, max_chars)
    history_room = room - used
    kept, elided = select_history(actions, action_cost, history_room, max_actions, payload.get("call"), cost)
    fitted = {
        **payload,
        "user_request": [*first, *kept_middle, latest]
        if isinstance(payload["user_request"], list)
        else latest,
        "history": kept,
    }
    trimmed = {
        "actions": len(actions) - len(kept),
        "user_messages": len(middle) - len(kept_middle),
        "shortened_user_messages": cut,
        "elided_result": elided,
        "elided_first_message": shortened,
    }
    return fitted, trimmed


def prefit(payload, limit, user_cap, max_actions):
    """Character-level pass for the client: keep the JSON request under `limit` bytes and within schema limits."""

    def size(value):
        return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    try:
        history = payload.get("history") or []
        if (
            size(payload) <= limit
            and len(SEPARATOR.join(user_messages(payload))) <= user_cap
            and len(history) <= max_actions
        ):
            return payload, None
        base = size({**payload, "user_request": "", "history": []})
        budget = limit
        for _ in range(4):
            fitted, trimmed = fit(payload, size, budget, base, user_cap=user_cap, max_actions=max_actions)
            if fitted is None:
                break
            if size(fitted) <= limit:
                return fitted, trimmed
            budget = budget * 3 // 4
    except (AttributeError, KeyError, TypeError, ValueError):
        pass  # malformed input: schema validation rejects it and the caller returns review
    return payload, None


def merge(*parts):
    """Combine trimmed counts from the client and daemon passes; None when nothing was trimmed."""
    total = {
        "actions": 0,
        "user_messages": 0,
        "shortened_user_messages": 0,
        "elided_result": False,
        "elided_first_message": False,
    }
    for part in parts:
        for key, value in (part or {}).items():
            total[key] = (total[key] or value) if isinstance(value, bool) else total[key] + value
    return total if any(total.values()) else None


def describe(trimmed):
    if not trimmed:
        return ""
    parts = []
    if trimmed.get("actions"):
        parts.append(f"{trimmed['actions']} older actions")
    if trimmed.get("user_messages"):
        parts.append(f"{trimmed['user_messages']} earlier user messages")
    if cut := trimmed.get("shortened_user_messages"):
        parts.append(f"the middle of {cut} earlier user message{'s' if cut > 1 else ''}")
    if trimmed.get("elided_first_message"):
        parts.append("the middle of the first user message")
    if trimmed.get("elided_result"):
        parts.append("the middle of the latest tool output")
    return "; context fitted, omitted " + ", ".join(parts) if parts else ""
