"""Deterministic rule-based tau-bench user: faithful-by-construction.

Parses the hidden instruction for identity + goal facts, states the goal
up front, then reveals facts only when asked (keyword matching), quoting IDs
exactly. STOPs when the agent signals completion. No LLM: reproducible,
fast, and it cannot invert the task (the failure mode of the 8B LLM user).
Absolute scores are NOT comparable to GPT-4o-user tau-bench runs; only
within-study regime gaps are claimed.
"""
from __future__ import annotations

import re

GOAL_KEEP = ("want", "need", "return", "exchange", "change", "cancel", "book",
             "fly", "order", "modify", "prefer", "pay", "insurance", "baggage",
             "reservation", "flight", "seat", "trip")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"\.\s+|\.$", text.strip()) if s.strip()]


class TemplateUser:
    def __init__(self):
        self.name = ""
        self.zip = ""
        self.email = ""
        self.user_id = ""
        self.goal = ""
        self.goal_sentences: list[str] = []
        self.turns = 0

    def reset(self, instruction: str | None = None) -> str:
        self.turns = 0
        text = instruction or ""
        m = re.search(r"Your name is ([A-Z][a-z]+ [A-Z][a-z]+)", text)
        if not m:
            m = re.search(r"You are ([A-Z][a-z]+ [A-Z][a-z]+) in \d{5}", text)
        self.name = m.group(1) if m else ""
        m = re.search(r"zip code is (\d{5})", text) or re.search(r" in (\d{5})\b", text)
        self.zip = m.group(1) if m else ""
        m = re.search(r"[\w.+-]+@[\w.-]+", text)
        self.email = m.group(0) if m else ""
        m = re.search(r"[Uu]ser id is (\w+)", text)
        self.user_id = m.group(1) if m else ""
        keep = []
        for s in _sentences(text):
            low = s.lower()
            if re.match(r"your name is ", low):
                continue
            if re.match(r"your user id is ", low):
                continue
            if re.match(r"you are .+ in \d{5}$", low):
                continue
            if re.match(r"you are [a-z, ]+$", low) and not any(k in low for k in GOAL_KEEP):
                continue  # personality clause ("You are confident, organized.")
            if low.startswith("you are reactive"):
                continue  # behavior note, not goal
            if "birthday" in low:
                continue  # pointer, answered on demand
            keep.append(s)
        self.goal_sentences = keep
        self.goal = ". ".join(keep) + ("." if keep else "")
        who = f"my user ID is {self.user_id}. " if self.user_id else (
            f"I'm {self.name}. " if self.name else "")
        return f"Hi, {who}{self.goal}"

    def step(self, content: str) -> str:
        self.turns += 1
        m = content.lower()
        # 1. Conversation enders.
        if "anything else" in m or "all set" in m or "goodbye" in m:
            return "Thanks for your help! ###STOP###"
        # 2. Identity facts.
        if "email" in m or "e-mail" in m:
            if self.email:
                return f"My email is {self.email}."
            return (f"I don't remember my email — please use my name ({self.name})"
                    f" and zip ({self.zip}).")
        if "zip" in m:
            if self.zip:
                return f"My zip code is {self.zip}."
            return f"I don't have a zip on file — my user ID is {self.user_id}."
        if "your name" in m or "what is your name" in m or "who am i" in m:
            if self.name:
                return f"I'm {self.name}, zip {self.zip}."
            return f"My user ID is {self.user_id}."
        if "user id" in m or "user_id" in m:
            if self.user_id:
                return f"My user ID is {self.user_id}."
            return (f"I don't know my user ID — I'm {self.name}, zip {self.zip}."
                    " Please look it up.")
        # 3. Order / reservation IDs (only when explicitly asked for).
        if ("order id" in m or "order number" in m or "reservation" in m
                or ("what" in m and "order" in m and "?" in m)):
            ids = re.findall(r"#[A-Z0-9]+", self.goal)
            if ids:
                return f"The ID is {', '.join(ids)}."
            return ("I don't remember the exact ID. What I know: " + self.goal[:500])
        # 4. Items / products.
        if "item" in m or "product" in m:
            if ":" in self.goal:
                return "The items are: " + self.goal.split(":", 1)[1].strip()[:300]
            return "As I said: " + self.goal[:400]
        # 5. Payment.
        if "payment" in m or "pay " in m or "card" in m or "certificate" in m:
            pays = re.findall(r"(?:credit_card|paypal|gift_card)_\d+", self.goal)
            if pays:
                return f"Use {', '.join(pays)}."
            return "Use the payment method on my account."
        # 6. Address.
        if "address" in m:
            return "Please use the address on my account."
        # 7. Birthday (airline certificates).
        if "birthday" in m or "birth" in m or "dob" in m:
            return "My birthday is in my user profile."
        # 8. Airline specifics: quote matching goal sentences.
        if any(w in m for w in ("baggage", "bag ", "insurance", "economy", "business",
                                "direct", "stopover", "flight", "seat", "cabin")):
            words = set(re.findall(r"[a-z]{4,}", m))
            hits = [s for s in self.goal_sentences
                    if words & set(re.findall(r"[a-z]{4,}", s.lower()))]
            if hits:
                return " ".join(hits[:2]) + "."
        # 9. Authorization.
        if ("?" in m and any(w in m for w in ("proceed", "go ahead", "authorize", "confirm"))
                and not any(w in m for w in ("email", "zip", "name", "address", "id"))):
            return "Yes, I authorize this. Please proceed."
        # 10. Completion claims without questions.
        if "?" not in m and any(w in m for w in ("processed", "completed", "done",
                                                 "finished", "resolved", "placed")):
            return "Great, thanks! ###STOP###"
        # 11. Default: restate goal.
        return "To recap what I need: " + self.goal[:600]

    def get_total_cost(self) -> float:
        return 0.0
