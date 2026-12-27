"""Hinglish questions for the built-in rules: "region wise revenue dikhao" -> "show revenue by region".

AI models understand Hinglish themselves and get the original text. Only words that carry meaning for
an analysis are mapped, and only when the text clearly contains Hindi, so English is never touched.
"""
from __future__ import annotations

import re

# Words that are Hindi and not also English words or likely column values.
_CLEAR = re.compile(r"\b(kya|kitn[aei]|kitney|sabse|dikhao|dikha|batao|bata|bana[od]?|banao|banado|karo|kardo|kyu|kyun|kyon|hai|hain|"
                    r"zyada|jyada|jyaada|zyaada|hisaab|hisab|mein|mujhe|mera|mere|meri|kaun|kaunsa|kaunse|konsa|konse|kaunsi|konsi|kis|kiska|kiski|kiske|kisne|"
                    r"har|ausat|mahin[ae]|saal|pichl[ae]|agl[ae]|gir[ai]?|gaya|gayi|gaye|badha|badhi|badh|chahiye|nikalo|karke|kaise|wala|wale|saaf|"
                    r"theek|thik|bikri|kamai|grahak|tulna|galti|dikkat|raha|rahe|rahi|unka|jinka|baare|karna|jinke|jinki|wise|kaha|kahan|pais[ae]|ladki|ladkiya|ladkiyan|ladke)\b", re.I)

_STEPS: list[tuple[str, str]] = [
    # "west aur east me se kaha zyada": a choice between two
    (r"\b([\w-]+)\s+(?:aur|ya)\s+([\w-]+)\s+(?:mein|me|mai)\s+(?:se\s+)?(?:kaha+n?|kis\s*(?:me|mein|ka|ki|ke)?|kaun\s*s?[aei]?|kons[aei])\b", r"\1 or \2"),
    (r"\bkitn[ei]\s+k[aei]\s+(?:hai|tha|thi|the|h)\b", " "),
    (r"\bhar\s+mahine\b(.*?)\b(?:deta|dete|deti|bharta|bharte|bharti)\b", r"\1 pays every month"),
    (r"\bbik(?:ta|ti|te|a|e|i)\b", "units sold"),
    (r"\b(average|avg|ausat)\s+kitn[aei]\b", r"\1"),
    (r"\bpais[aeo]n?\b", "money"),
    (r"\bladki(?:y+a+n?|yon?|on)?\b", "girls"), (r"\bladk(?:e|a|on?)\b", "boys"),
    (r"\bsabse\s+(?:zyada|jyada|jyaada|zyaada|bad[aei]|unch[ae]|mehng[ae]|acch?[aei]|achh?[aei])\b", "highest"),
    (r"\bsabse\s+(?:kam|chhot[aei]|chot[aei]|sast[aei]|kharab|bekar)\b", "lowest"),
    (r"\b(\d[\d,.]*)\s+se\s+(?:zyada|jyada|jyaada|zyaada|upar|bad[aei])\b", r"greater than \1"),
    (r"\b(\d[\d,.]*)\s+se\s+(?:kam|neeche|niche|chhot[aei])\b", r"less than \1"),
    (r"\b(?:kam\s+(?:hua|hui|hue|ho\s+gay[aie])|gir\s+gay[aie]|gir[aei]|ghat\s+gay[aie]|ghat[aei])\b", "fell"),
    (r"\b(?:zyada\s+(?:hua|hui|hue)|badh\s+gay[aie]|badh[aei])\b", "increased"),
    (r"\b(?:kyu|kyun|kyon|kis\s+wajah\s+se)\b", "why"),
    (r"\b(?:kitn[aei]\s+(?:percent|pratishat|%))\b", "what percentage of"),
    # leaving: "chhod ke chale gaye", "chhodte hai"
    (r"\b(?:chh?o[dr]|chh?hod)\s*(?:ke|kar|kr)?\s*(?:chal[aei]\s+)?(?:gay[aie]|diya|di|chuke)\b|\bchal[aei]\s+gay[aie]\b", "left"),
    (r"\bchh?o[dr](?:te|ta|ti|enge|ne|na)\b", "leave"),
    (r"\bba(?:c+h+)+[aeo]n?\b", "students"),
    (r"\bkitn[ei]\s+(?:log|grahak)\b", "how many customers"),
    (r"\bkitn[ei]\b", "how many"),
    (r"\b(?:total\s+)?kitn?a\b", "total"),
    (r"\bkul\b", "total"),
    (r"\bausat(?:an)?\b", "average"),
    (r"\bmahin[ae]\b", "month"), (r"\bsaal\b", "year"), (r"\bhaft[ae]\b", "week"),
    (r"\bpichl[aei]\b", "last"), (r"\bagl[aei]\b", "next"),
    (r"\bbikri\b", "sales"), (r"\bkamai\b", "revenue"), (r"\bgrahak(?:on)?\b", "customers"),
    (r"\b(?:galtiya+n?|galti|dikkat(?:ein|en)?|gadbad)\b", "problems"),
    (r"\b(?:saaf|clean)\s+(?:kar\s*(?:do|o|ke\s+do)?|karo|kardo)\b", "clean"),
    (r"\b(?:ke\s+)?ba+re\s+(?:mein|me|mai)\b", "about"), (r"\bkaise\b", "how to"),
    (r"\bkam\s+kar(?:e|en|ein|na|ne|u|un)\b", "reduce"), (r"\bbadha(?:ye|ne|na|yen|u|un)\b", "increase"),
    (r"\btulna\b", "compare"), (r"\banumaan\b", "forecast"),
    (r"\b(?:bana\s*(?:o|do|ke\s+do|dijiye)|banado|taiy+ar\s+kar(?:o|\s+do))\b", "create"),
    (r"\b(?:dikha\s*(?:o|do|dijiye)|bata\s*(?:o|do|dijiye)|nikal(?:o|\s+do)|de\s+do|dedo)\b", "show"),
    (r"\b(?:check|train|compare|analyse|analyze|predict)\s+kar(?:o|\s+do|ke\s+(?:do|batao))\b", lambda m: m[0].split()[0]),
]
_FILLER = re.compile(r"\b(?:ka|ki|ke|ko|kaa|hai|hain|tha|thi|the|h|mein|me|mai|se|ne|to|toh|bhi|hi|mera|mere|meri|mujhe|humara|hamara|hamare|apna|"
                     r"kya|kar|karo|kardo|karke|karna|chahiye|zara|jara|please|plz|bhai|yaar|yr|ekdum|ekdam|ho|hua|hui|hue|gaya|gayi|gaye|raha|rahe|rahi|"
                     r"liye|wala|wale|wali|aa|aaya|aayi|aata|aati|hota|hoti|hote|hoga|hogi|honge|karte|karta|karti|kiya|kiye|"
                     r"liya|diya|diye|aaye|aate|mila|mile|milta|milti|wo|woh|unk[aie]|jo|hum|humne|abhi|tak|show)\b", re.I)


def is_hinglish(text: str) -> bool:
    return bool(_CLEAR.search(text))


# "sabse zyada revenue wale region me ...": the first of two steps
_FIRST_STEP = re.compile(r"\b(?:jis\s+)?sabse\s+(zyada|jyada|jyaada|zyaada|kam)\s+(\w+(?:\s+\w+)?)\s+wal[aei]\s+(\w+)\s+(?:mein|me|mai|ka|ki|ke|se)\b", re.I)


_TIMES = {"day", "week", "month", "quarter", "year", "din", "hafte", "mahine", "mahina", "saal"}


def to_english(text: str) -> str:
    if not is_hinglish(text):
        return text
    if (m := _FIRST_STEP.search(text)) and len((text[:m.start()] + text[m.end():]).split()) >= 3:
        measure = to_english(f"{m[2]} batao")
        rest = to_english(f"{text[:m.start()]} {text[m.end():]} batao")
        return f"in the {m[3]} with the {'lowest' if m[1].lower() == 'kam' else 'highest'} {measure}, {rest}"
    # A quoted value, and "South ka revenue" -> "revenue for South", must keep its spelling.
    t = " " + text.strip().rstrip("?.!। ") + " "
    for pattern, new in _STEPS:
        t = re.sub(pattern, new, t, flags=re.I)
    t = re.sub(r"\b(?:zyada|jyada|jyaada|zyaada)\b", "more", t, flags=re.I)
    if re.search(r"\bkis(?:k[aei]|ne)\b", t, re.I):  # "science me highest number kiske aaye"
        t = " who has" + re.sub(r"\bkis(?:k[aei]|ne)\b", " ", t, flags=re.I)
    groups: list[str] = []

    def by(m: re.Match) -> str:
        groups.append(m[1])
        return " "
    # "region wise", "contract ke hisaab se", "har month", "region by region"
    t = re.sub(r"\b([\w-]+)[\s-]+(?:wise|ke\s+(?:hisaab|hisab|anusar|according)(?:\s+(?:se|to))?)\b", by, t, flags=re.I)
    t = re.sub(r"\b(?:har|prati)\s+(?:ek\s+)?([\w-]+)(?:\s+(?:ka|ki|ke|mein|me|se)\b)?", by, t, flags=re.I)
    which = re.search(r"\b(?:kis|kaun\s*s[aei]|kons[aei]|kaun)\s+([\w-]+)(?:\s+(?:ka|ki|ke|mein|me|ne|se)\b)?", t, re.I)
    if which:
        t = t[:which.start()] + " " + t[which.end():]
    joined = re.sub(r"\baur\b", "and", t, flags=re.I)
    words = re.sub(r"\s+", " ", _FILLER.sub(" ", joined)).strip()
    if which:
        words = f"which {which[1]} has {words}"
    words = re.sub(r"^(.*?\bhas )?((?:(?!how many|which)[\w-]+ ){0,2}[\w-]+) (highest|lowest)$", lambda m: f"{m[1] or ''}{m[3]} {m[2]}", words)
    if groups:
        best = len(groups) == 1 and re.search(r"\b(?:highest|lowest|top|best|worst)\b", words)
        words += f" in each {groups[0]}" if best and groups[0].lower() not in _TIMES else " by " + " and ".join(groups)
    if m := re.match(r"(.*\S)\s+why\s+(fell|increased)\b(.*)", words, re.I):  # "revenue june why fell"
        words = f"why {m[1]} {m[2]}{m[3]}"
    return words.strip() or text
