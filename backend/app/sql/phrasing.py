"""Everyday wording -> the words this dataset uses, before the built-in rules read a question.

- `fix_spelling` : "regoin" -> "region", only towards words the data or the parser knows, and always reported
- `adapt`        : "women" -> "Female", "left us" -> "churned", when the dataset has that value or column
- `not_understood`: content words nothing in the data or the parser accounts for. "Profit margin by region"
                   must not be answered with an order count and no warning.
"""
from __future__ import annotations

import re

from app.services.names import spaced
from app.sql.conditions import iso_dates
# Words the parser acts on. Spelling is corrected towards these and the dataset's own words.
PARSER_WORDS = set("""
which what how many much highest lowest most least best worst top bottom average total count number percentage percent share
proportion fraction rate median maximum minimum largest smallest biggest cheapest expensive revenue sales money income earnings turnover
customers customer orders order transactions units items quantity monthly weekly daily yearly quarterly month week year quarter day trend
compare difference differences gap change weekday weekdays weekend weekends half anything between before after since until above below over under more less than fewer unique different distinct value values typical
spending spent likely churned forecast predict unusual percentile deviation variance correlation january february march april june july august september october november december
""".split())

# Ordinary words that carry no condition of their own, so ignoring them is safe. Never "corrected" either.
_ORDINARY = set("""
a about across actually again all also am an and any anyone are around as ask at available away be because been being bill bills both bought bring
brings but buy buyers by called came can case cases check clients come comes coming could currently data dataset did do does doing done each
earn earned earning earns either else entire ever every everyone exactly file find first for from gave generate generated generates get gets give
given gives go goes going good got great had happen happened has have having he hello help her here high him his i if in individual inside into is
it its just keep kind know last like list look looking low made main make makes making may me mean mostly much my name named names need new next
no none not now of off often on one ones only open opened or other our ours out overall own paid part pay paying payments pays people per person
place placed please possible put rather record records ranked rank ranking result results row rows rupees rs inr dollars said same say see seen sell selling sells she shop
shopped should show shown shows single size so sold some someone something split still such table take tell that the their them then there these
they thing things this those through time times to together today two type types up us usd use used uses using user users versus very vs want was way we
went were when where whether while who whom whose will with within without would yes yet you your three four five six seven eight nine ten
bigger smaller higher lower larger greater equal least max min avg sum aov breakdown amount amounts add added adding between breakup
answer calculate compute display present long longer longest short shorter shortest spend spends worth figure figures performance performed perform
performs generally usually normally common popular frequent frequently whole combined altogether summary period dates date ago past previous
change changed never zero nothing exceed exceeds exceeding least atleast
excluding except fewest better worse scored score than having exact exactly tenure stay stayed staying charged charge charges cost costs costing
q1 q2 q3 q4 jan feb mar apr may jun jul aug sep sept oct nov dec don doesn didn isn aren wasn haven hasn won re ve ll
""".split())
# Talk around a question. Nothing here can name a column, a value or a condition; words that could ("late", "profit",
# "early", "online", "refund") must stay out, because leaving them out of an answer has to be reported.
_CHATTY = set("""
hey hello hiya okay well sure thanks thank thx kindly guys guy team folks everybody somebody anybody buddy sir madam dear friend friends
wondering wonder curious wish hope hoping needed wanting wanted trying try tried help helps helping check checking checked guess think thought
thinking believe suppose heard hear say saying tell telling told ask asking asked question questions answer explain idea ideas clue sense
matter matters interested interesting important useful quick fast moment second seconds minute bit little lot lots bunch plenty couple few several
big huge massive tiny small great nice fine okay bad really very quite pretty rather too also just simply maybe perhaps probably please
terms regarding concerning regards respect based basis according accordance depending related relation relative compared comparing against
kind kinds sort sorts type types way ways manner thing stuff piece pieces part parts side sides group groups grouped overall general generally
receive received receives receiving gotten getting obtain obtained collect collected bringing brought generate generating produce produced
happen happening occurs occurred seen looks looked seems seem appear appears turn turned turns end ended ending start started starting
number numbers figure stats statistic statistics info information detail details report view display displayed listing
usual usually normal regular average typically currently presently nowadays lately recently mostly mainly chiefly
actual exact precise approximate approx around nearly almost about roughly close
having being gone went came coming stand stands standing sit sits run runs running work works worked working going
any anything everything nothing whichever whatever whoever wherever someone people persons human humans
would should could might must shall can cannot let lets supposed able
also then than thus hence therefore however though although because since while still already yet again once twice
""".split()) - {"regular", "recently", "lately", "new"}
_NOT_FILLER = {"early", "family", "supply", "july", "weekly", "daily", "assembly", "elderly", "italy", "recently", "yearly", "friendly", "online"}
_CHAT_SPELLING = {"mny": "many", "hw": "how", "wat": "what", "wht": "what", "wich": "which", "whch": "which", "ppl": "people", "pls": "please",
                  "plz": "please", "avrg": "average", "nd": "and", "frm": "from", "tht": "that", "thr": "there", "cust": "customers", "qty": "quantity"}
# Another name for a column, used only when the data has the column and not the word: (end of the column name, words)
_COLUMN_WORDS = [("region", r"areas?|zones?|territor(?:y|ies)"), ("contract", r"plans?|packages?"), ("section", r"batch(?:es)?")]
_ENDINGS = ("s", "es", "ed", "d", "ing", "ly", "er", "r", "al")

_VALUE_WORDS = {
    "female": r"wom[ae]n|girls?|lad(?:y|ies)|females",
    "male": r"m[ae]n|boys?|gents|males",
}
_CHURN = re.compile(r"^(churn(ed)?|attrition)$", re.I)
_MONEY = re.compile(r"(^|_)(charges?|bill|fees?|payment|amount)(_|$)", re.I)


def _column_words(profile: dict) -> set[str]:
    return {w for c in profile["column_profiles"] for w in re.findall(r"[a-z0-9]+", c["name"].lower())}


def _value_words(profile: dict) -> set[str]:
    return {w for c in profile["column_profiles"] for v in c.get("top_values") or []
            for w in re.findall(r"[a-z0-9]+", str(v["value"]).lower())}


def vocabulary(profile: dict) -> set[str]:
    return _column_words(profile) | _value_words(profile)


def _known(word: str, words: set[str]) -> bool:
    if word in words or word.isdigit():
        return True
    if word.endswith("ies") and word[:-3] + "y" in words:
        return True
    if any(word.endswith(e) and (word[:-len(e)] in words or word[:-len(e)] + "e" in words) for e in _ENDINGS if len(word) - len(e) >= 3):
        return True
    return any(word + e in words for e in ("s", "es", "ed", "d"))


def _distance(a: str, b: str) -> int:
    """Edits between two words; swapping two neighbours counts as one."""
    prev2, prev = [], list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            best = min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                best = min(best, prev2[j - 2] + 1)
            row.append(best)
        prev2, prev = prev, row
    return prev[-1]


def fix_spelling(text: str, vocab: set[str]) -> tuple[str, list[tuple[str, str]]]:
    """-> (text, [(as typed, as read)]). A word is changed only if it is unknown and one known word is clearly nearest."""
    targets = {w for w in vocab | PARSER_WORDS if len(w) >= 4 and w.isalpha()}
    known, fixes = vocab | PARSER_WORDS | _ORDINARY, []

    def fix(m: re.Match) -> str:
        word = m.group(0).lower()
        if _known(word, known):
            return m.group(0)
        near: dict[int, set[str]] = {}
        for t in targets | {w + "s" for w in vocab if len(w) >= 4 and w.isalpha()}:
            if t[0] != word[0] or abs(len(t) - len(word)) > 2:
                continue
            d = _distance(word, t)
            # In short words another letter usually makes another word ("prime" is not "price").
            swapped = len(t) == len(word) and sorted(t) != sorted(word)
            if d == 1 and not (len(word) <= 5 and swapped) or d == 2 and len(word) >= 8:
                near.setdefault(d, set()).add(t)
        if not near:
            return m.group(0)
        best = near[min(near)]
        if len(best) > 1:
            best = {b for b in best if b in vocab} or best
        if len({b.rstrip("s") for b in best}) > 1:
            return m.group(0)
        new = min(best, key=len)
        fixes.append((m.group(0), new))
        return new

    return re.sub(r"(?<![\w'])[A-Za-z]{4,}(?![\w'])", fix, text), fixes


def spelling_note(fixes: list[tuple[str, str]]) -> str:
    return "I read " + ", ".join(f"\"{a}\" as \"{b}\"" for a, b in fixes) + "."


_MONTH_NAME = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"


def adapt(text: str, profile: dict) -> str:
    """Rewrite everyday words as this dataset's own words. Text without such words comes back unchanged."""
    cols = profile["column_profiles"]
    values, names = _value_words(profile), _column_words(profile)
    when = next((c for c in cols if c["semantic_type"] == "datetime" and c.get("min") and c.get("max")), None)
    out = iso_dates(spaced(text, [c["name"] for c in cols]).replace("\u2019", "'"), set(range(int(str(when["min"])[:4]), int(str(when["max"])[:4]) + 1)) if when else set())
    # "mode of payment" is the payment method, or whatever this data calls it
    for c in profile["column_profiles"]:
        if m := re.fullmatch(r"(payment|transport|travel|delivery|shipping|shipment)(?:_(?:mode|method|type))?", c["name"].lower()):
            out = re.sub(rf"\bmodes? of {m[1]}\b", c["name"].replace("_", " "), out, flags=re.I)
    out = re.sub(r"\b[a-z]{2,5}\b", lambda m: _CHAT_SPELLING.get(m[0].lower(), m[0]) if m[0].lower() not in names | values else m[0], out, flags=re.I)
    out = re.sub(r"\bi mean\b|\bin terms of\b|\bgoing by\b", " ", out, flags=re.I)
    out = re.sub(r"\bstrongest\b", "highest", re.sub(r"\b(?:weakest|poorest)\b", "lowest", out, flags=re.I), flags=re.I)
    out = re.sub(r"\b(?:not including|not counting|leaving out|apart from|other than|except for|ignoring|but not)\b", "excluding", out, flags=re.I)
    for ending, words in _COLUMN_WORDS:
        if ending in names:
            out = re.sub(rf"\b(?:{words})\b", lambda m: m[0] if m[0].lower() in names | values else ending, out, flags=re.I)
    if m := re.search(r"\b(?:what|which) (?:kind|type|sort|group)s? of (\w+)", out, re.I):  # "type of customer" -> customer_segment
        noun = m[1].lower().rstrip("s")
        col = next((c["name"] for c in cols if re.fullmatch(rf"{re.escape(noun)}_(?:segment|type|category|group|class|tier)", c["name"].lower())), None)
        out = out[:m.start()] + f"which {col.replace('_', ' ') if col else m[1]}" + out[m.end():]
    out = re.sub(rf"^.*?\bthe (?:student|person|customer|employee|pupil|child|kid)\s+(?:with|having|who (?:has|got|scored))\s+(?:the )?"
                 r"(?=(?:second |third )?(?:highest|lowest|best|worst|most|least|biggest)\b)", "who has the ", out, flags=re.I)
    if "student" in names:
        out = re.sub(r"\b(?:kids|children|pupils)\b|\b(?:the|whole|entire) class\b", "students", out, flags=re.I)
    if any(re.search(r"(^|_)(customer|client|user)_?id$", c["name"].lower()) for c in cols):
        out = re.sub(r"\b(?:shopper|subscriber|consumer|client|member|folk)s\b", lambda m: m[0] if {m[0].lower(), m[0].lower()[:-1]} & (names | values) else "customers", out, flags=re.I)
    for c in cols:  # "don't have internet" -> the value "No internet"
        for v in c.get("top_values") or []:
            if m := re.fullmatch(r"no (\w+(?: \w+)?)", str(v["value"]), re.I):
                out = re.sub(rf"\b(?:(?:do|does|did)(?:n'?t| not) (?:have|use|take)|without|(?:have|has|with) no)\s+(?:any |an |a |the )?{re.escape(m[1])}(?: service| connection)?\b",
                             str(v["value"]), out, flags=re.I)
    out = re.sub(r"\b(?:came|stood|ranked|finished|is|was) (second|third|fourth|fifth|2nd|3rd|4th|5th)\b(?! \w*est\b)", r"has the \1 highest", out, flags=re.I)
    out = re.sub(r"\bwho (?:came|stood|ranked|finished) (?:first|1st|on top)\b|\bwho topped\b", "who has the highest", out, flags=re.I)
    out = re.sub(r"\bclass average\b", "average", out, flags=re.I)
    for value, words in _VALUE_WORDS.items():
        if value in values:
            out = re.sub(rf"\b(?:{words})\b", value, out, flags=re.I)
    if any(_CHURN.match(c["name"]) for c in cols):
        out = re.sub(r"\b(?:are|is|were|have)?\s*still (?:with us|here|active|subscribed|customers)\b", " have not churned", out, flags=re.I)
        if not re.search(r"\bchurn", out, re.I):
            out = re.sub(r"\b(?:have |has )?(?:left|gone)\b(?: us\b)?", "churned", out, flags=re.I)
        if not re.search(r"\bchurn|\bleav", out, re.I):
            out = re.sub(r"\b(who|that|which)\s+(?:have\s+|has\s+|had\s+)?(?:stay(?:ed|s)?|remain(?:ed|s)?)\b", r"\1 have not churned", out, flags=re.I)
    pay = [c["name"] for c in cols if c["semantic_type"] == "numeric" and re.search(r"(^|_)(salary|wages?|ctc|pay)(_|$)", c["name"].lower())]
    if len(pay) == 1:
        said = pay[0].replace("_", " ")
        out = re.sub(r"\b(highest|lowest|best|most|least|worst)[- ]paid (\w+)", lambda m: f"which {m[2]} has the {'lowest' if m[1].lower() in {'lowest', 'least', 'worst'} else 'highest'} {said}", out, flags=re.I)
        out = re.sub(r"\b(?:earn(?:s|ing|ed)?|(?:is|are|get|gets|getting) paid|paid)(?= (?:more|less|over|above|below|under|at least|between)\b)", f"with {said}", out, flags=re.I)
    kinds = {w: str(v["value"]) for c in cols if c["semantic_type"] in {"categorical", "boolean"} and c.get("unique", 9) <= 3 for v in c.get("top_values") or []
             for w in (str(v["value"]).lower(), str(v["value"]).lower() + "ure", str(v["value"]).lower() + "ing")}
    out = re.sub(r"\b(\w+) (?:percentage|percent|rate)\b", lambda m: f"percentage of rows that are {kinds[m[1].lower()]}" if m[1].lower() in kinds else m[0], out, flags=re.I)
    tenure = [c["name"] for c in cols if c["semantic_type"] == "numeric" and "tenure" in c["name"].lower()]
    if len(tenure) == 1:
        out = re.sub(r"\b(longest|shortest)\b(?: (?:time|period|stretch))?(.*?)\b(?:been with us|stay(?:ed)?(?: with us)?|with us)\b(?: in (?:months|years|days))?",
                     lambda m: f"{'highest' if m[1].lower() == 'longest' else 'lowest'} {tenure[0].replace('_', ' ')}{m[2]}", out, flags=re.I)
        out = re.sub(r"\bhow long (?:do|does|did|have|has)\b(.*?)\b(?:stay(?:ed)?|remain(?:ed)?|been)\b(?: with us| customers?)?",
                     lambda m: f"average {tenure[0].replace('_', ' ')} of{m[1]}", out, flags=re.I)
    monthly = next((c["name"] for c in cols if c["semantic_type"] == "numeric" and "monthly" in c["name"].lower()
                    and _MONEY.search(c["name"])), None)
    if monthly:
        said = monthly.replace("_", " ")
        out = re.sub(r"\b(?:pay|spend)s?\s+(?=(?:more|less)\s+than\s+[a-z])", f"have {said} ", out, flags=re.I)  # "pay more than people who stay"
        out = re.sub(r"\b(?:pays?|paying|spends?|billed)\s+(?:us\s+)?(?:each|every|per|a)\s+month\b", said, out, flags=re.I)
        out = re.sub(r"\b(?:bills?|fees?|charges?|payments?)\s+(?:per|a|each|every)\s+month\b|\bmonthly\s+(?:bills?|fees?|payments?)\b", said, out, flags=re.I)
    if any(re.search(r"(^|_)(customer|client|user)_?id$", c["name"].lower()) for c in cols) and not re.search(r"\brate\b|percent|%|share", out, re.I):
        out = re.sub(r"\b(?:repeat|returning) (?:customers?|buyers?)\b", "customers who ordered more than 1 times", out, flags=re.I)
        out = re.sub(r"\bordered (?:only |just )?(?:once|one time)(?: only)?\b", "ordered less than 2 times", out, flags=re.I)
        out = re.sub(r"\bordered (?:more than once|again)\b", "ordered more than 1 times", out, flags=re.I)
    # "march to may 2024", "march and april 2024": the year belongs to both
    out = re.sub(rf"\b({_MONTH_NAME})(\s*(?:,|and|or|to|till|until|through|vs\.?|versus|-)\s*)(?={_MONTH_NAME}\s+((?:19|20)\d\d)\b)", r"\1 \3\2", out, flags=re.I)
    out = re.sub(r"\b(first|second|third|fourth) quarter\b", lambda m: "q" + str(["first", "second", "third", "fourth"].index(m[1].lower()) + 1), out, flags=re.I)
    if len(quarters := re.findall(r"\bq[1-4]\b", out, re.I)) == 2 and len(set(years := re.findall(r"\b(?:19|20)\d\d\b", out))) == 1 and len(years) == 1:
        out = re.sub(r"\b(q[1-4])\b(?!\s+(?:of\s+)?(?:19|20)\d\d)", rf"\1 {years[0]}", out, flags=re.I)  # "q1 2024 vs q2"
    if "people" not in names and any(re.search(r"(^|_)(customer|client|user)_?id$", c["name"].lower()) for c in cols):
        out = re.sub(r"\bpeople\b", "customers", out, flags=re.I)
    return out


def not_understood(question: str, profile: dict) -> list[str]:
    known = vocabulary(profile) | PARSER_WORDS | _ORDINARY | _CHATTY
    if any(_CHURN.match(c["name"]) for c in profile["column_profiles"]):
        known |= {"leave", "leaving", "left", "quit", "cancel", "cancelled"}
    for c in profile["column_profiles"]:
        if c["semantic_type"] == "datetime":  # joining_date: "joined", "join"
            known |= {w[:-3] for w in c["name"].lower().split("_") if w.endswith("ing") and len(w) > 5}
    words = re.findall(r"(?<![\w'])[a-z]{3,}(?![\w'])", question.lower().replace("_", " "))
    return list(dict.fromkeys(w for w in words if not _known(w, known) and not (w.endswith("ly") and len(w) > 5 and w not in _NOT_FILLER)))
