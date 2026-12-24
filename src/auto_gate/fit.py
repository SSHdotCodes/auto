"""Fit a long session into the classifier's context instead of refusing it (`auto configure --fit-context`).

Priority, highest first: the proposed call; the latest user message, always whole; the first user message; the newest
completed actions (guaranteed up to half of the remaining room); the other user messages, short ones whole before the
start and end of long ones; older actions that share rare identifiers with the call (branch names, paths, hosts, ids);
then more of the newest actions. Everything kept stays in its original order.
If the call, the latest user message, the first one and the newest action cannot all fit (the last two with their middle
cut out if they are long), nothing is trimmed and the caller returns review.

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


NO_LIMIT = 10**15  # characters; an integer, so shares of it can be computed
MIN_KEEP = 200  # characters worth keeping of a shortened text; less than this is the same as dropping it
MIN_CUT = (
    MIN_KEEP + len(ELISION) + 17
)  # characters a shortened text needs; a shorter text stays whole or goes


def cut_to(message, size, allowed, max_chars, cost, separator):
    """`message` shortened to cost at most `allowed`, with its new size, or None if too little of it would be left."""
    keep = min(int(len(message) * allowed / max(1, size)), max_chars) - len(ELISION) - 16
    while keep >= MIN_KEEP:
        shortened = shorten(message, keep)
        new_size = cost(shortened) + separator
        if new_size <= allowed:
            return shortened, new_size
        # Text is not evenly dense, so the cut can cost more than its share.
        keep = max(MIN_KEEP, keep // 2) if keep > MIN_KEEP else 0
    return None


def cut_action(action, size, allowed, cost, newline):
    """`action` with the middle of its arguments and result cut to cost at most `allowed`, or None if it cannot fit."""
    args, result = text(action.get("args", {})), text(action.get("result", ""))
    keep = max(MIN_KEEP, int((len(args) + len(result)) * allowed / max(1, size)) - len(ELISION))
    while keep >= MIN_KEEP:
        args_keep = max(keep // 2, keep - len(result))
        shortened = {
            **action,
            "args": action.get("args", {}) if len(args) <= args_keep else shorten(args, args_keep),
            "result": shorten(result, max(keep // 2, keep - len(args))),
        }
        if cost(action_text(shortened)) + newline <= allowed:
            return shortened
        keep = max(MIN_KEEP, keep * 3 // 4) if keep > MIN_KEEP else 0
    return None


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


def select_history(actions, action_cost, room, max_actions, call):
    """The newest action, then newer actions up to half the room, then older actions that share rare identifiers with
    the call, then more of the newest. Returned in their original order. The caller made sure the newest fits."""
    if not actions:
        return []
    cap = len(actions) if max_actions is None else max_actions
    start = len(actions) - 1
    chosen, used = {start}, action_cost(start)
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
    return [actions[i] for i in sorted(chosen)]


def user_messages(payload):
    """The user's messages, oldest first. Plain text is one message: where one ended and the next began is unknown,
    so none of it can be dropped safely."""
    value = payload["user_request"]
    return [m for m in value if m.strip()] or [""] if isinstance(value, list) else [value]


def fair_share(sizes, room):
    """The largest equal share of `room`, when sizes below it leave what they don't need to the others."""
    left = room
    for i, size in enumerate(sorted(sizes)):
        share = left // (len(sizes) - i)
        if size > share:
            return share
        left -= size
    return room


def select_messages(messages, cost, room, max_chars):
    """Earlier user messages that fit `room`, in their original order, and how many of them were shortened.

    If each message got an equal share of the room, with what short ones leave going to the others, some would fit
    whole. Those are kept first, so no paste can push out a short instruction such as "never touch prod". Then come
    the ones too short to cut, then the rest with the middle cut out of any that takes more than its share, an eighth
    of the room, or the least a cut needs. Newest first in each group."""
    separator = cost(SEPARATOR)
    sizes = [cost(m) + separator for m in messages]
    lengths = [len(m) + len(SEPARATOR) for m in messages]
    share, char_share = fair_share(sizes, room), fair_share(lengths, max_chars)
    char_limit = max(char_share, max_chars // 8, MIN_CUT + len(SEPARATOR))

    def group(i):
        return (
            0 if sizes[i] <= share and lengths[i] <= char_share else 1 if len(messages[i]) <= MIN_CUT else 2
        )

    chosen, shortened, used, chars = {}, 0, 0, 0
    for i in sorted(reversed(range(len(messages))), key=group):
        message, size = messages[i], sizes[i]
        limit = max(share, room // 8, math.ceil(size * min(1, MIN_CUT / max(1, len(message)))))
        allowed, free_chars = min(limit, room - used), min(char_limit, max_chars - chars) - len(SEPARATOR)
        if size > limit or len(message) > free_chars:
            cut = cut_to(message, size, allowed, free_chars, cost, separator)
            if cut:
                message, size = cut
                shortened += 1
            elif size > room - used or lengths[i] > max_chars - chars:
                continue
        elif size > allowed:
            continue
        chosen[i] = message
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
    costs = {}

    def action_cost(i):
        if i not in costs:
            costs[i] = cost(action_text(actions[i])) + newline
        return costs[i]

    max_chars = NO_LIMIT if user_cap is None else user_cap - user_chars
    shortened = elided = False
    if first:
        size = cost(first[0]) + sep
        if size > room // 2 or len(first[0]) > max_chars // 2:
            # The opening message would crowd out everything else (say, a pasted log): keep its start and end.
            cut = cut_to(first[0], size, room // 4, max_chars // 2, cost, sep)
            if cut:
                first, size, shortened = [cut[0]], cut[1], True
        if size > room or len(first[0]) + len(SEPARATOR) > max_chars:
            return None, None
        room -= size
        max_chars -= len(first[0]) + len(SEPARATOR)
    # Newest actions first, up to half the room: recent provenance (what the agent just read) matters most.
    reserved = min(action_cost(len(actions) - 1), room // 2) if actions else 0
    for i in reversed(range(len(actions) - 1)):
        if reserved + action_cost(i) > room // 2:
            break
        reserved += action_cost(i)
    kept_middle, cut_messages, used = select_messages(middle, cost, room - reserved, max_chars)
    if actions and action_cost(len(actions) - 1) > room - used:
        # The newest action is what the agent is reacting to, so it is never left out. If it is too long (say, a huge
        # file read), its middle is; if even that does not fit, the other messages make as much room as it needs.
        whole, size = actions[-1], action_cost(len(actions) - 1)

        def newest_in(allowed):
            return whole if size <= allowed else cut_action(whole, size, allowed, cost, newline)

        newest = newest_in(room - used)
        if newest is None:
            newest = next((cut for part in range(5, 9) if (cut := newest_in(room * part // 8))), None)
            if newest is None:
                return None, None
            left = room - cost(action_text(newest)) - newline
            kept_middle, cut_messages, used = select_messages(middle, cost, left, max_chars)
            newest = newest_in(room - used) or newest
        elided = newest is not whole
        actions[-1] = newest
        del costs[len(actions) - 1]
    history_room = room - used
    kept = select_history(actions, action_cost, history_room, max_actions, payload.get("call"))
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
        "shortened_user_messages": cut_messages,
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
        parts.append("the middle of the latest action")
    return "; context fitted, omitted " + ", ".join(parts) if parts else ""
