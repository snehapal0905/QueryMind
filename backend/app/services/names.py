"""Words inside a joined column name: UnitPrice, customerID and invoiceno."""
from __future__ import annotations

import re

_CASE = re.compile(r"(?<=[a-z][a-z])(?=[A-Z])|(?<=[a-z]\d)(?=[A-Z][a-z])|(?<=[A-Z]\d)(?=[A-Z][a-z])|(?<=[A-Z])(?=[A-Z][a-z]{2})")
# All in one case there is nothing to see, so only pairs that are surely two words.
_FIRST = ("unit|sales?|total|order|invoice|customer|client|product|payment|purchase|transaction|store|employee|student|account|user|item|"
          "monthly|yearly|annual|ship|delivery|birth|start|end|due|join(?:ing)?|list|selling|cost|discount|tax|net|gross")
_SECOND = "price|amount|amt|value|id|no|num|number|date|time|name|type|category|status|method|mode|city|state|region|country|charges?|sales|cost|quantity|qty|rate|code|score|age|segment"
_PAIR = re.compile(rf"^({_FIRST})({_SECOND})$", re.I)


def split_name(name: str) -> str:
    """"UnitPrice" -> "Unit_Price". A name that already has separate words is left as it is."""
    if re.search(r"[\W_]", name):
        return name
    if name == name.lower() or name == name.upper():
        m = _PAIR.match(name)
        return f"{m[1]}_{m[2]}" if m and name.lower() != "username" else name
    return _CASE.sub("_", name)


def spaced(text: str, columns: list[str]) -> str:
    """"average UnitPrice" -> "average unit price", for columns whose name has several words."""
    for c in columns:
        words = c.replace("_", " ").strip()
        joined = words.replace(" ", "")
        if " " in words and len(joined) >= 5:
            text = re.sub(rf"(?<![\w]){re.escape(joined)}(?![\w])", words.lower(), text, flags=re.I)
    return text
