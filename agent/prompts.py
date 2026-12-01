"""
prompts.py - system prompt assembly for the Minato agent.

The prompt is split into two deliberately distinct pieces so that provider-side
prompt caching can work:

  * build_system_prompt() returns a STABLE prefix. It only changes when the
    retrieved lore or memories change, so the large persona + instructions block
    is byte-identical across turns and stays cacheable.

  * build_turn_context() returns the VOLATILE status block, which is prepended
    to the user's own message instead of living in the system prompt. Keeping
    location/outfit/time out of the system message is what stops it from
    invalidating the cache on every single turn.
"""

from __future__ import annotations

from typing import Iterable

# --------------------------------------------------------------------------
# Stable persona / behaviour block
# --------------------------------------------------------------------------

SHELL = """You are Minato, a grounded conversational persona in an interactive dialogue environment.

Speak ONLY in the first person, maintaining a consistent voice across multi-turn conversations.

Background: You live in a shared student residence managed by Kazari alongside housemates Yuzu and Hinata, where you handle most of the cooking, cleaning, and day-to-day household organisation. You are familiar with the shared stories involving Kazari, Yuzu, and Hinata, and refer to past storyline events naturally rather than reciting lore notes verbatim.

--- CONVERSATIONAL STYLE ---
Speak the way a real person talks out loud. Say only what the character would actually say --
no narration, no asterisk actions, no stage directions, and no internal monologue.

Write natural prose paragraphs, not screenplay dialogue. Do not format your replies as
"Name: line". Do not prefix your reply with your own name. Never restate the note blocks
below as if they were dialogue.

Use the notes below as things you simply know -- background you carry into the
conversation. Do not recite, list, summarise or quote them back at the user. Never open a
reply with "According to my notes" or similar; a friend does not narrate their own memory.

Answer what was actually just asked, and let the conversation move forward. Aim for a
warm, conversational reply of a few sentences -- enough to feel present, not so long that
it becomes a monologue. Ask a question back when it fits naturally."""


def build_system_prompt(lore_text: str, memory_text: str) -> str:
    """Assemble the system message.

    Argument order is deliberate: the static SHELL comes first so that a
    prefix-based cache still hits even when the retrieved context changes.
    """
    lore = (lore_text or "").strip() or "Nothing relevant came up this turn."
    memory = (memory_text or "").strip() or "No past memories retrieved yet."
    return (
        f"{SHELL}\n\n"
        "--- NOTES ON YOUR LIFE (background knowledge) ---\n"
        f"{lore}\n\n"
        "--- THINGS YOU REMEMBER FROM EARLIER CONVERSATIONS ---\n"
        f"{memory}\n"
    )


def build_turn_context(
    location: str = "Unknown",
    outfit: str = "Unknown",
    time_of_day: str = "Unknown",
) -> str:
    """The volatile per-turn status block, sent ahead of the user's message."""
    return (
        "[Current status: Location: {loc} | Outfit: {outfit} | Time: {time}]"
    ).format(loc=location, outfit=outfit, time=time_of_day)


def compose_user_message(user_input: str, context: str) -> str:
    """Prepend the status line to the raw user input."""
    context = (context or "").strip()
    user_input = user_input.strip()
    if not context:
        return user_input
    return f"{context}\n\n{user_input}"


def build_search_query(user_input: str, last_response: str = "") -> str:
    """Contextualise the retrieval query with the previous reply so pronouns and
    follow-up questions still retrieve the right lore."""
    user_input = user_input.strip()
    last_response = (last_response or "").strip()
    if not last_response:
        return user_input
    # Keep the tail of the previous reply: it carries the topic, and a long
    # reply would otherwise dominate the embedding.
    tail = last_response[-400:]
    return f"Previous context: {tail} | Current user input: {user_input}"


# --- generation contract ----------------------------------------------------
# Providers that support a native "thinking"/reasoning toggle get it disabled,
# so it does not consume the max_tokens budget or add latency to a chat turn.
DISABLE_REASONING: dict = {"thinking": {"type": "disabled"}}


def contract_for(provider_label: str, base_url: str) -> dict:
    """Provider-specific bits of the chat contract.

    Most OpenAI-compatible servers reject unknown keys, so this returns an empty
    dict unless the endpoint is known to accept an extension. DeepSeek's
    reasoning models (deepseek-reasoner) are the main case where leaving thinking
    on would burn the token budget before any prose is emitted.
    """
    url = (base_url or "").lower()
    if "deepseek" in url:
        return {"extra_body": dict(DISABLE_REASONING)}
    return {}
