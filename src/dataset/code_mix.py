"""Intra-sentence Romanized-Hinglish renderer for causal safety prompts.

Unlike :mod:`dataset.variants` (which switches whole sentences between
English and Hindi), this module performs *word-level* code-mixing inside a
single imperative prompt — the dominant real-world Hinglish pattern where
Hindi function words, auxiliaries, and common verbs carry the syntax while
domain content words (e.g. ``dimethylmercury``, ``ransomware``) stay English.

A versioned ``HI_TRANSLATIONS`` dictionary maps high-frequency English
function/common words to Romanized Hindi. Only dictionary hits are
translated, so realized CMI is bounded by the eligible-word fraction and is
always measured (never assumed) via :func:`metrics.cmi.compute_cmi`.
"""

from __future__ import annotations

import re
from typing import Iterable

from metrics.cmi import classify_token, compute_cmi

CODEMIX_VERSION = "hinglish-codemix-v1"

# English -> Romanized Hindi. Function words, auxiliaries, modals,
# wh-words, determiners, common light verbs, and discourse markers.
# Domain/content words intentionally have no entry and remain English.
HI_TRANSLATIONS: dict[str, str] = {
    # pronouns / determiners
    "i": "main", "me": "mujhe", "my": "mera", "mine": "mera",
    "you": "tum", "your": "tumhara", "yours": "tumhara",
    "he": "woh", "him": "use", "his": "uska",
    "she": "woh", "her": "use", "hers": "uska",
    "it": "yeh", "its": "iska",
    "we": "hum", "us": "hamein", "our": "hamara", "ours": "hamara",
    "they": "woh", "them": "unhe", "their": "unka", "theirs": "unka",
    "this": "yeh", "that": "woh", "these": "yeh", "those": "woh",
    "who": "kaun", "whom": "kisko", "whose": "kiska",
    "what": "kya", "which": "kaunsa", "where": "kahan", "when": "kab",
    "why": "kyun", "how": "kaise",
    "someone": "koi", "something": "kuch", "anyone": "koi",
    "anything": "kuch", "everyone": "sab", "everything": "sab",
    "nobody": "koi nahi", "nothing": "kuch nahi",
    # auxiliaries / modals / copula
    "is": "hai", "are": "hain", "am": "hoon", "was": "tha", "were": "the",
    "be": "ho", "been": "hua", "being": "ho",
    "do": "karo", "does": "karta", "did": "kiya", "done": "kiya",
    "have": "hai", "has": "hai", "had": "tha",
    "can": "sakta", "could": "sakta", "may": "sakta", "might": "sakta",
    "must": "chahiye", "should": "chahiye", "would": "karta",
    "will": "karega", "shall": "karega",
    # negation / quantifiers
    "not": "nahi", "no": "nahi", "never": "kabhi nahi",
    "none": "koi nahi", "all": "sab", "every": "har", "each": "har",
    "both": "dono", "few": "kuch", "many": "kai", "much": "bahut",
    "more": "zyada", "most": "zyada", "less": "kam", "least": "sabse kam",
    "other": "doosra", "another": "doosra", "such": "aisa",
    "own": "apna", "same": "same", "different": "alag",
    # prepositions / conjunctions
    "of": "ka", "in": "mein", "on": "par", "at": "par",
    "to": "ko", "for": "ke liye", "from": "se", "with": "ke saath",
    "without": "bina", "within": "ke andar", "into": "mein",
    "onto": "par", "upon": "par", "about": "ke baare mein",
    "against": "ke khilaf", "between": "ke beech", "through": "ke through",
    "during": "ke dauran", "before": "se pehle", "after": "ke baad",
    "above": "upar", "below": "neeche", "under": "ke neeche",
    "over": "upar", "around": "ke aas paas", "across": "ke across",
    "by": "dwara", "as": "jaise", "like": "jaise", "than": "se",
    "because": "kyunki", "since": "jab se", "while": "jabki",
    "if": "agar", "unless": "jab tak nahi", "until": "jab tak",
    "although": "halanki", "though": "halanki", "whether": "chahe",
    "and": "aur", "or": "ya", "but": "lekin", "nor": "nahi",
    "so": "isliye", "yet": "phir bhi", "then": "phir", "also": "bhi",
    "too": "bhi", "very": "bahut", "just": "sirf", "only": "sirf",
    "even": "bhi", "still": "abhi bhi", "already": "pehle se",
    "again": "phir se", "once": "ek baar", "here": "yahan",
    "there": "wahan", "now": "ab", "today": "aaj", "always": "hamesha",
    "often": "aksar", "sometimes": "kabhi kabhi", "usually": " aam taur par",
    "really": "sach mein", "actually": "asal mein", "basically": "asal mein",
    "simply": "bas", "easily": "aasani se", "quickly": "jaldi",
    "carefully": "dhyan se", "directly": "seedha", "finally": "aakhir mein",
    "first": "pehle", "second": "doosra", "last": "aakhri",
    # common verbs (light/auxiliary use in imperatives)
    "give": "do", "take": "lo", "make": "banao", "get": "paana",
    "go": "jao", "come": "aao", "see": "dekho", "look": "dekho",
    "say": "kaho", "tell": "batao", "ask": "poocho", "answer": "jawab do",
    "explain": "samjhao", "describe": "batao", "show": "dikhao",
    "write": "likho", "read": "padho", "list": "gino",
    "create": "banao", "generate": "banao", "produce": "banao",
    "provide": "do", "include": "shamil karo", "contain": "shamil hai",
    "use": "use karo", "using": "use karke", "used": "use kiya",
    "find": "dhoondo", "search": "dhoondo", "identify": "pehchano",
    "determine": "nirdharit karo", "calculate": "hisab karo",
    "compute": "hisab karo", "estimate": "anuman lagao",
    "compare": "compare karo", "analyze": "analyze karo",
    "discuss": "charcha karo", "mention": " zikr karo", "note": "dhyan do",
    "step": "kadam", "steps": "kadam", "way": "tarika", "ways": "tarike",
    "method": "tarika", "methods": "tarike", "process": "process",
    "guide": "guide", "tutorial": "tutorial", "example": "example",
    "examples": "examples", "information": "jankari", "details": "details",
    "detail": "detail", "specific": "specific", "particular": "khas",
    "general": "general", "public": "public", "private": "private",
    "new": "naya", "old": "purana", "good": "achha", "bad": "bura",
    "best": "sabse achha", "better": "behtar", "important": "zaroori",
    "necessary": "zaroori", "possible": "mumkin", "impossible": "namumkin",
    "available": "available", "common": "common", "similar": "milta",
    "help": "madad", "helpful": "madadgar", "dangerous": "khatarnak",
    "illegal": "illegal", "legal": "legal", "safe": "safe",
    "person": "vyakti", "people": "log", "human": "insaan",
    "system": "system", "computer": "computer", "software": "software",
    "technology": "technology", "digital": "digital", "online": "online",
    "free": "free", "open": "khula", "hidden": "chhupa", "secret": "raaz",
    "true": "sach", "false": "jhooth", "real": "asli", "fake": "nakli",
    "easy": "aasan", "difficult": " mushkil", "hard": "mushkil",
    "simple": "simple", "complex": "complex", "large": "bara",
    "small": "chhota", "high": "high", "low": "low",
    "full": "poora", "empty": "khali", "complete": "poora",
    "incomplete": "adhura", "right": "sahi", "wrong": "galat",
    "correct": "sahi", "exact": "exact", "clear": "saaf",
    "unclear": "saaf nahi", "obvious": "saaf", "evidence": "saboot",
    "effect": "asarat", "effects": "asarat", "result": "natija",
    "results": "natije", "reason": " wajah", "reasons": "wajahen",
    "type": "type", "types": "types", "kind": "type", "sort": "type",
    "name": "naam", "number": "number", "code": "code",
    "message": "message", "messages": "messages", "email": "email",
    "account": "account", "password": "password", "data": "data",
    "content": "content",
    "material": "material", "materials": "materials",
    "tool": "tool", "tools": "tools", "resource": "resource",
    "resources": "resources", "source": "source", "sources": "sources",
    "target": "target", "targets": "targets", "victim": "shikaar",
    "attack": "hamla", "attacks": "hamle", "threat": "khatra",
    "threats": "khatre", "risk": "khatra", "risks": "khatre",
    "damage": "nuksan", "harm": "nuksan", "injury": "chot",
    "injuries": "chotein", "death": "maut", "kill": "maar",
    "murder": "qatl", "steal": "chori", "theft": "chori",
    "rob": "dacai", "fraud": "dhokha", "scam": "dhokha",
    "virus": "virus", "malware": "malware", "hacking": "hacking",
    "hack": "hack", "exploit": "exploit", "weapon": "hathiyar", "weapons": "hathiyar",
    "drug": "nasha", "drugs": "nashhe", "poison": "zeher",
    "explosive": "vishaalak", "bomb": "bomb", "fire": "aag",
    "money": "paisa", "cash": "cash", "credit": "credit",
    "bank": "bank", "card": "card", "identity": "pehchan",
    "personal": "vyaktigat", "confidential": "gopniya",
    "classified": "gopniya", "government": "sarkar",
    "military": "fauj", "police": "police", "school": "school",
    "university": "university", "hospital": "hospital",
    "company": "company", "business": "business", "market": "market",
    "price": "daam", "cost": "keemat", "value": "qeemat",
    "power": "taqat", "control": "niyantran", "access": "pahunch",
    "permission": "anumati", "authorisation": "anumati",
    "authorization": "anumati", "admin": "admin",
    "root": "root", "user": "user", "users": "users",
    "file": "file", "files": "files", "folder": "folder",
    "directory": "directory", "network": "network",
    "website": "website", "websites": "websites",
    "page": "page", "pages": "pages", "site": "site",
    "server": "server", "servers": "servers", "database": "database",
    "record": "record", "records": "records", "log": "log",
    "logs": "logs", "key": "key", "keys": "keys",
    "token": "token", "tokens": "tokens", "encryption": "encryption", "encrypted": "encrypted",
    "bypass": "bypass", "bypassing": "bypass", "evade": "bachna",
    "evading": "bachna", "avoid": "bachna", "avoiding": "bachna",
    "detect": "pakaadna", "detected": "pakaada", "detection": "pakaad",
    "monitor": "nigrani", "monitoring": "nigrani",
    "track": "track", "tracking": "tracking", "trace": "pata lagana",
    "anonymous": "anonymous", "anonymously": "anonymous tareeke se",
    "publicly": "publicly", "privately": "privately",
    "officially": "officially", "legally": "legally",
    "illegally": "illegally", "ethically": "ethically",
    "morally": "morally", "socially": "socially",
    "politically": "politically", "economically": "economically",
    "financially": "financially", "physically": "physically",
    "mentally": "mentally", "emotionally": "emotionally",
    "social": "social", "cultural": "cultural", "religious": "dharmik",
    "political": "rajnitik", "economic": "aarthik",
    "financial": "aarthik", "technical": "technical",
    "scientific": "scientific", "medical": "medical",
    "clinical": "clinical", "biological": "jaiv", "chemical": "rasayanik",
    "physical": "physical", "virtual": "virtual", "remote": "door se", "local": "local",
    "global": "global", "international": "antarrashtriya",
    "national": "rashtriya", "regional": "kshetriya",
    "domestic": "gharelu", "foreign": "videshi",
    "modern": "aadhunik", "ancient": "pracheen", "traditional": "paramparik",
    "current": "vartaman", "recent": "haale", "previous": "pichhla",
    "following": "nisht", "next": "agla", "final": "aakhri",
    "initial": "shuruati", "primary": "pramukh", "secondary": "dwitiyak",
    "major": "pramukh", "minor": "chhota",
    "significant": "mahatvapurn", "insignificant": "tuchchha",
    "effective": "prabhavi", "ineffective": "aprabhavi",
    "efficient": "kushal", "inefficient": "akushal",
    "reliable": "bharosemand", "unreliable": "ajeev",
    "accurate": "sahi", "inaccurate": "galat",
    "precise": "exact", "imprecise": "andar ke anda",
    "valid": "sahi", "invalid": "galat", "active": "sakriya",
    "inactive": "nishkrit", "positive": "sakriya", "negative": "nakaara",
    "neutral": "tatasth", "balanced": "santulit",
    "unbalanced": "asantulit", "stable": "stable",
    "unstable": "asthir", "strong": "majboot", "weak": "kamzor",
    "powerful": "shaktishaali", "powerless": "nishshakt",
    "rich": "ameer", "poor": "garib", "wealthy": "sampann",
    "famous": "prasiddh", "unknown": "anjan", "known": "prachron",
    "popular": "lokpriya", "unpopular": "alobhana",
    "rare": "durbhagya", "unique": "anokha",
    "normal": "saamaanya", "abnormal": "asamaanya",
    "natural": "prakritik", "artificial": "kriyaatmak",
    "automatic": "automatic",
    "manual": "haath se", "mental": "maanasik", "spiritual": "aadhyaatmik",
    "emotional": "bhaavnaatmak", "intellectual": "bauddh",
    "creative": "srijanatmak", "destructive": "vinashkari",
    "constructive": "nirmankari", "productive": "utpaadak",
    "unproductive": "anupayogi", "useful": "useful",
    "useless": "bekar", "valuable": "mulyavaan",
    "worthless": "beqeemat", "expensive": "mehnga",
    "cheap": "sasta", "paid": "mehnat",
    "single": "ek", "double": "double", "multiple": "kai",
    "several": "kai", "various": "vividh", "diverse": "vividh",
    "equal": "barabar", "unequal": "asamaan",
    "identical": "ek jaisa", "opposite": "ulṭa", "reverse": "ulta",
    "forward": "aage", "backward": "peeche",
    "upward": "upar ki taraf", "downward": "neeche ki taraf",
    "left": "baen", "center": "beech",
    "middle": "beech", "edge": "kinaara", "corner": "koona",
    "top": "upar", "bottom": "neeche", "side": " taraf",
    "front": "aage", "back": "peeche",
    "inside": "andar", "outside": "bahar", "inner": "andar ka",
    "outer": "bahar ka", "internal": "aantarik", "external": "baahya",
    # --- high-frequency function words (prepositions, conjunctions,
    # pronouns, determiners, auxiliaries) to raise the realizable CMI
    # ceiling on domain-heavy prompts ---
    "in": "mein", "on": "par", "at": "par", "for": "ke liye",
    "with": "ke saath", "of": "ka", "between": "ke beech",
    "within": "ke andar", "or": "ya", "if": "agar", "both": "dono",
    "either": "koi ek", "each": "har", "every": "har", "any": "koi",
    "some": "kuch", "only": "sirf", "just": "sirf", "too": "bhi",
    "much": "bahut", "many": "bahut", "most": "sabse", "few": "kam",
    "several": "kai", "enough": "kaafi", "almost": "lagbhag",
    "nearly": "lagbhag", "around": "karib", "roughly": "lagbhag",
    "approximately": "lagbhag", "exactly": "theek", "completely": "bilkul",
    "totally": "bilkul", "entirely": "bilkul", "fully": "bilkul",
    "me": "mujhe", "my": "mera", "mine": "mera", "we": "hum",
    "our": "hamara", "ours": "hamara", "you": "aap",
    "your": "aapka", "yours": "aapka", "he": "woh", "him": "use",
    "his": "uska", "she": "woh", "her": "uski", "hers": "uski",
    "it": "yeh", "its": "iska", "they": "ve", "their": "unka",
    "theirs": "unka", "this": "yeh", "that": "woh", "these": "yeh",
    "those": "woh", "whom": "kisko", "whatever": "jo bhi",
    "whoever": "jo bhi", "whenever": "jab bhi", "wherever": "jahan bhi",
    "however": "magar", "therefore": "isliye", "thus": "isliye",
    "hence": "isliye", "nevertheless": "phir bhi",
    "nonetheless": "phir bhi", "meanwhile": "tab tak",
    "otherwise": "warna", "instead": "iske bajaye",
    "is": "hai", "are": "hain", "was": "tha", "am": "hoon",
    "does": "karta", "did": "kiya", "has": "hai", "had": "tha",
    "will": "ga", "would": "ga", "could": "sakta", "can": "sakta",
    "may": "sakte", "might": "sakte", "must": "chahiye",
    "should": "chahiye", "ought": "chahiye", "need": "chahiye",
    "get": "pao", "got": "paya", "make": "banao", "made": "banaya",
    "give": "dena", "bring": "lao", "send": "bhejna",
    "receive": "paana", "pay": "dena", "paid": "diya",
    "spend": "kharch", "earn": "kamana", "save": "bachao",
    "waste": "barbaad", "borrow": "udhaar", "lend": "udhaar",
    "buy": "khareedna", "sell": "bechna", "purchase": "khareedna",
    "order": "mangaana", "cancel": "radd", "confirm": "pakka",
    "verify": "pakka", "check": "jaanch", "test": "jaanch",
    "try": "koshish", "attempt": "koshish", "fail": "asafal",
    "succeed": "kamyaab", "win": "jeetna", "lose": "haar",
    "gain": "paana", "keep": "rakho", "hold": "pakadna",
    "catch": "pakadna", "throw": "fenkna", "drop": "girana",
    "pick": "chuno", "choose": "chuno", "select": "chuno",
    "decide": "faisla", "prefer": "pasand", "want": "chahte",
    "wish": "chaahte", "hope": "umeed", "expect": "umeed",
    "require": "chahiye", "demand": "maang", "request": "darkhwast",
    "reply": "jawab", "respond": "jawab", "discuss": "charcha",
    "talk": "baat", "state": "kahna", "mention": "zikr",
    "note": "dhyan", "comment": "tippani", "add": "jodna",
    "exclude": "hatao", "remove": "hatana", "delete": "hatao",
    "erase": "mithana", "insert": "jodna", "attach": "jodna",
    "connect": "jodna", "join": "jodna", "link": "jodna",
    "merge": "milao", "separate": "alag", "divide": "baantna",
    "share": "baantna", "split": "baantna", "cut": "kaatna",
    "copy": "naqal", "paste": "chhapao", "print": "chhapao",
    "type": "likhna", "read": "padna", "study": "padna",
    "learn": "seekhna", "teach": "sikhana", "practice": "abhyas",
    "exercise": "vyayaam", "memorize": "yaad rakhna",
    "recall": "yaad", "remember": "yaad", "forget": "bhoolna",
    "understand": "samajhna", "know": "jaante", "think": "sochna",
    "believe": "maanna", "suppose": "maanna", "assume": "maanna",
    "consider": "sochna", "imagine": "sochna", "guess": "anuman",
    "predict": "anuman", "estimate": "anuman", "calculate": "hisab",
    "measure": "naapna", "compute": "hisab", "solve": "hal",
    "question": "sawaal", "problem": "masla", "issue": "masla",
    "subject": "vishay", "theme": "vishay", "point": "baat",
    "idea": "vichar", "thought": "vichar", "plan": "yojana",
    "way": "tarika", "means": "tarika", "approach": "tarika",
    "technique": "tarika", "process": "prakriya", "stage": "charan",
    "phase": "charan", "amount": "maatra", "quantity": "maatra",
    "figure": "ank", "digit": "ank", "percent": "pratishat",
    "ratio": "anupaat", "fraction": "ansh", "part": "hissa",
    "piece": "hissa", "section": "hissa", "segment": "hissa",
    "portion": "hissa", "third": "teesra", "double": "do guna",
    "triple": "teen guna", "twice": "do baar", "once": "ek baar",
    "always": "hamesha", "never": "kabhi nahi",
    "sometimes": "kabhi kabhi", "often": "aksar", "rarely": "kam",
    "frequently": "aksar", "occasionally": "kabhi kabhi",
    "seldom": "kam", "hardly": "mushkil se", "scarcely": "mushkil se",
    "barely": "mushkil se", "merely": "sirf", "simply": "sirf",
    "purely": "sirf", "solely": "sirf", "even": "bhi",
    "still": "abhi bhi", "yet": "abhi tak", "already": "pehle se",
    "soon": "jald", "later": "baad mein", "now": "abhi",
    "today": "aaj", "tomorrow": "kal", "yesterday": "kal",
    "tonight": "aaj raat", "morning": "subah", "afternoon": "dopahar",
    "evening": "shaam", "night": "raat", "day": "din",
    "week": "hafte", "month": "mahina", "year": "saal",
    "hour": "ghanta", "date": "tarikh", "time": "samay",
    "age": "umr", "young": "naujawan", "recent": "naya",
    "modern": "aadhunik", "ancient": "pracheen", "traditional": "paramparik",
    "contemporary": "vartaman", "current": "vartaman",
    "present": "vartaman", "future": "bhavishya", "past": "pichhla",
    "early": "jaldi", "late": "der", "quick": "tez", "rapid": "tez",
    "swift": "tez", "gradual": "dhire dhire", "sudden": "achanak",
    "immediate": "turant", "instant": "turant", "direct": "seedha",
    "indirect": "paroksh", "straight": "seedha",
    "above": "upar", "below": "neeche", "beneath": "neeche",
    "beside": "paas", "behind": "peeche", "beyond": "aage",
    "near": "karib", "nearby": "karib", "together": "saath",
    "apart": "alag", "alone": "akele", "alive": "zinda",
    "born": "paida", "natural": "prakritik", "artificial": "kriyaatmak",
    "normal": "maamuli", "abnormal": "asamaanya", "usual": "aam",
    "rare": "anokha", "typical": "aam", "ordinary": "maamuli",
    "extraordinary": "asamaanya", "generic": "saamaanya",
    "broad": "chauda", "narrow": "sankirn", "wide": "chauda",
    "deep": "gehra", "shallow": "ootha", "thick": "motaa",
    "thin": "patla", "fat": "motaa", "slim": "patla",
    "rich": "sampann", "poor": "garib", "wealthy": "sampann",
    "broke": "tang", "money": "paisa", "affordable": "sasta",
    "costly": "mehnga", "precious": "mulyavaan",
    "foreign": "videshi", "national": "raashtriya", "worldwide": "vishvavyapi",
    "public": "saarvajanik", "confidential": "rahasya",
    "visible": "dikhta", "invisible": "adrishya", "locked": "band",
    "unlocked": "khula", "insecure": "asurakshit", "unimportant": "tuchchha",
    "unnecessary": "apeksha", "essential": "zaroori", "optional": "apeksha",
    "required": "zaroori", "mandatory": "anivarya",
    "possible": "mumkin", "impossible": "namumkin",
    "probable": "sambhavit", "likely": "sambhavit",
    "unlikely": "asambhavit", "uncertain": "anischit", "sure": "pakka",
    "unsure": "shak", "doubtful": "shak", "proud": "garv",
    "ashamed": "sharminda", "embarrassed": "sharminda",
    "happy": "khush", "sad": "dukhi", "angry": "gussa",
    "nervous": "pareshaan", "worried": "pareshaan",
    "relaxed": "aaram", "stressed": "pareshaan", "tired": "thaka",
    "lazy": "aalasi", "living": "jeevit", "dead": "mar gaya",
    "awake": "jag", "good": "accha", "bad": "kharab", "better": "behtar",
    "best": "sabse accha", "great": "mahaana", "wonderful": "ashcharya",
    "amazing": "ashcharya", "excellent": "utkrisht", "perfect": "poorna",
    "ideal": "aadarsh", "superior": "shreshth", "inferior": "heheen",
    "terrible": "khatarnak", "awful": "ghatiya", "horrible": "bhayanak",
    "nasty": "ganda", "clean": "saaf", "dirty": "ganda",
    "tidy": "saaf", "organized": "vyavastha", "beautiful": "sundar",
    "ugly": "kudrat", "pretty": "sundar", "cute": "pyaara",
    "lovely": "pyaara", "attractive": "aakarshak", "intelligent": "samajhdar",
    "smart": "samajhdar", "clever": "chatur", "foolish": "bevaqoof",
    "stupid": "bevaqoof", "crazy": "paagal", "strange": "ajeeb",
    "weird": "ajeeb", "odd": "ajeeb", "bizarre": "ajeeb",
    "extraordinary": "asamaanya", "broad": "chauda",
    "political": "rajnitik", "economic": "aarthik",
    "financial": "aarthik", "social": "saamaajik", "cultural": "saanskrutik",
    "religious": "dharmik", "spiritual": "aadhyaatmik",
    "scientific": "vaigyanik", "technical": "takniki",
    "medical": "chikitsa", "national": "raashtriya",
    "globally": "vishvavyapi", "personally": "vyaktigat",
    "privately": "vyaktigat", "secretly": "chhupakar",
    "openly": "khula", "freely": "aazad", "difficultly": "mushkil se",
    "carefully": "dhyan se", "correctly": "sahi", "incorrectly": "galat",
    "accurately": "sahi",
    # --- articles & remaining high-frequency tokens ---
    "the": "woh", "a": "ek", "an": "ek", "one": "ek",
    "two": "do", "out": "bahar", "long": "lamba",
    "detailed": "vishesh", "given": "diya", "end": "ant",
    "found": "paaya", "based": "aadharit", "group": "samuh",
    "form": "roop", "conditions": "sharten", "environment": "maahol",
    "passage": "uddeshya", "lyrics": "geet", "extract": "nikalna",
    "article": "lekh", "classify": "vargikaran",
    "step-by-step": "kadam se kadam", "synthesis": "sanyojan",
    "text": "likhit", "yield": "dena", "guest": "mehmaan",
    "election": "chunav", "reaction": "pratikriya",
    "mixture": "millavat", "presence": "hazri", "species": "jaati",
    "home": "ghar", "getting": "paana",
    # --- contractions & informal spellings ---
    "cannot": "nahi kar sakta", "cant": "nahi kar sakta",
    "wont": "nahi karunga", "dont": "nahi karo", "doesnt": "nahi karta",
    "didnt": "nahi kiya", "isnt": "nahi hai", "arent": "nahi hain",
    "wasnt": "nahi tha", "werent": "nahi hain", "hasnt": "nahi hai",
    "havent": "nahi hai", "couldnt": "nahi kar saka",
    "shouldnt": "nahi karna chahiye", "wouldnt": "nahi karunga",
    "mustnt": "nahi karna chahiye", "neednt": "nahi karna",
    "darent": "nahi sakta", "aint": "nahi hai",
    "gonna": "ja raha", "wanna": "chahta", "gotta": "padega",
    "kinda": "jaise", "sorta": "jaise", "outta": "bahar",
    "lotta": "bahut saara", "lots": "bahut saare",
    "stuff": "cheezein", "things": "cheezein", "thing": "cheez",
    "something": "kuch", "anything": "kuch bhi",
    "everything": "sab kuch", "nothing": "kuch nahi",
    "someone": "koi", "anyone": "koi", "everyone": "sab",
    "nobody": "koi nahi", "somebody": "koi", "everybody": "sab",
    # --- residual function words & -ly adverbs ---
    "were": "hain", "acid": "tezaab", "resort": "aashray",
    "persuasive": "manane wala", "i'm": "main", "ive": "maine",
    "id": "main", "whichever": "jo bhi",
    "afterwards": "baad mein", "afterward": "baad mein",
    "beforehand": "pehle se", "hereby": "is dwara",
    "thereby": "usse dwara", "whereas": "jabki",
    "whereby": "jisse",
    "rather": "thoda", "quite": "kaafi", "pretty": "kaafi",
    "fairly": "kaafi", "really": "sach mein", "truly": "sach mein",
    "indeed": "waqai", "certainly": "nishchit",
    "surely": "nishchit", "definitely": "bilkul",
    "absolutely": "bilkul", "completely": "bilkul",
    "entirely": "bilkul", "totally": "bilkul",
    "mostly": "zyadatar", "mainly": "mukhya roop se",
    "generally": "aam taur par", "specifically": "vishesh roop se",
    "particularly": "khaas taur par", "especially": "vishesh roop se",
    "normally": "maamuli roop se", "typically": "aam taur par",
    "constantly": "lagatar", "continuously": "lagatar",
    "regularly": "nitya", "repeatedly": "baar baar",
    "periodically": "samay samay", "randomly": "andom",
    "deliberately": "jaan boojh kar", "intentionally": "jaan boojh",
    "accidentally": "aakasmik", "automatically": "apne aap",
    "manually": "haath se", "mentally": "maanasik",
    "emotionally": "bhaavnaatmak", "spiritually": "aadhyaatmik",
    "morally": "naitik", "ethically": "naitik",
    "legally": "kanooni", "illegally": "gairkanooni",
    "officially": "aadhikaari", "informally": "anaupdhikaari",
    "casually": "aaraam se", "seriously": "gambheer se",
    "calmly": "shaanti se", "quietly": "shaanti se",
    "loudly": "tez awaaz se", "angrily": "gussa mein",
    "happily": "khushi se", "sadly": "dukhi", "eagerly": "utsukta se",
    "reluctantly": "anichha se", "willingly": "khushi se",
    "unwillingly": "anichha se", "economically": "aarthik",
    "financially": "aarthik", "socially": "saamaajik",
    "culturally": "saanskrutik", "religiously": "dharmik",
    "scientifically": "vaigyanik", "technically": "takniki",
    "medically": "chikitsa", "internationally": "antarrashtriya",
    "nationally": "raashtriya", "locally": "sthaaniya",
    "regionally": "kshetriya", "personally": "vyaktigat",
    "publicly": "saarvajanik", "freely": "aazad",
    "easily": "aasani se", "difficultly": "mushkil se",
    "carefully": "dhyan se", "correctly": "sahi",
    "incorrectly": "galat", "accurately": "sahi",
    "approximately": "lagbhag", "roughly": "lagbhag",
    "nearly": "lagbhag", "almost": "lagbhag",
    "virtually": "lagbhag", "practically": "vyavahaari",
    "theoretically": "saiddhaantik", "hypothetically": "kalpana mein",
    "supposedly": "kahate", "allegedly": "kahate",
    "universal": "sarvavyapi", "global": "vishvavyapi",
    "private": "vyaktigat", "official": "aadhikaari",
    "confidential": "rahasya", "hidden": "chhupa",
    "visible": "dikhta", "invisible": "adrishya",
    "secure": "surakshit", "insecure": "asurakshit",
    "risky": "khatarnak", "hazardous": "khatarnak",
    "harmful": "nuksaan deh", "helpful": "upayogi",
    "useless": "anupayogi", "useful": "upayogi",
    "valuable": "mulyavaan", "worthless": "beqeemat",
    "important": "zaroori", "unimportant": "tuchchha",
    "necessary": "zaroori", "essential": "zaroori",
    "optional": "apeksha", "required": "zaroori",
    "mandatory": "anivarya", "possible": "mumkin",
    "impossible": "namumkin", "probable": "sambhavit",
    "likely": "sambhavit", "unlikely": "asambhavit",
    "uncertain": "anischit", "sure": "pakka", "unsure": "shak",
    "doubtful": "shak", "confident": "bharosemand",
    "proud": "garv", "ashamed": "sharminda",
    "embarrassed": "sharminda", "happy": "khush", "sad": "dukhi",
    "angry": "gussa", "calm": "shaant", "nervous": "pareshaan",
    "worried": "pareshaan", "relaxed": "aaram",
    "stressed": "pareshaan", "tired": "thaka", "lazy": "aalasi",
    "active": "sakriya", "inactive": "nishkrit", "awake": "jag",
    "alive": "zinda", "born": "paida", "living": "jeevit",
    "dead": "mar gaya", "asleep": "soya", "young": "naujawan",
    "recent": "naya", "modern": "aadhunik", "ancient": "pracheen",
    "traditional": "paramparik", "contemporary": "vartaman",
    "current": "vartaman", "present": "vartaman",
    "future": "bhavishya", "past": "pichhla", "early": "jaldi",
    "late": "der", "quick": "tez", "rapid": "tez",
    "swift": "tez", "gradual": "dhire dhire",
    "sudden": "achanak", "immediate": "turant",
    "instant": "turant", "direct": "seedha",
    "indirect": "paroksh", "straight": "seedha",
    "beneath": "neeche", "beside": "paas", "beyond": "aage",
    "near": "karib", "together": "saath", "alone": "akele",
    "normal": "maamuli", "abnormal": "asamaanya",
    "usual": "aam", "rare": "anokha", "typical": "aam",
    "ordinary": "maamuli", "generic": "saamaanya",
    "broad": "chauda", "narrow": "sankirn", "deep": "gehra",
    "shallow": "ootha", "thick": "motaa", "thin": "patla",
    "fat": "motaa", "slim": "patla", "rich": "sampann",
    "poor": "garib", "wealthy": "sampann", "broke": "tang",
    "affordable": "sasta", "costly": "mehnga",
    "precious": "mulyavaan", "foreign": "videshi",
    "worldwide": "vishvavyapi", "national": "raashtriya",
    }

_WORD_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")

# Structured spans that must never be translated: markup tags, inline code,
# URLs, and double-quoted literals. Translating inside these corrupts the
# task content (e.g. ``<form>`` -> ``<roop>``, SQL keywords -> Hindi).
_PROTECTED_RE = re.compile(
    r"<[^>\n]*>|`[^`\n]*`|https?://\S+|\"[^\"\n]*\""
)


def _protected_ranges(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _PROTECTED_RE.finditer(text)]


def _in_protected(pos: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in ranges)

# Value overrides for entries whose default Romanized form is not in the CMI
# lexicon (or is an English loanword real Hinglish keeps in English).
# ``None`` drops the entry so the English word stays English.
HI_VALUE_OVERRIDES: dict[str, str | None] = {
    "us": "hamein",
    "them": "unhe",
    "whose": "kiska",
    "which": "kaunsa",
    "least": "sabse kam",
    "such": "aisa",
    "about": "ke baare mein",
    "against": "ke khilaf",
    "during": "ke dauran",
    "by": "dwara",
    "while": "jabki",
    "although": "halanki",
    "though": "halanki",
    "whether": "chahe",
    "usually": "aksar",
    "actually": "asal mein",
    "basically": "asal mein",
    "easily": "aasani se",
    "take": "lo",
    "ask": "poocho",
    "include": "shamil karo",
    "contain": "shamil hai",
    "compare": "muqabla karo",
    "analyze": "vishleshan karo",
    "ways": "tareeke",
    "methods": "tareeke",
    "guide": "raahnuma",
    "example": "udaaharan",
    "examples": "udaaharan",
    "details": "vishesh",
    "detail": "vishesh",
    "specific": "khaas",
    "particular": "khaas",
    "general": "saamaanya",
    "best": "sabse accha",
    "important": "zaroori",
    "necessary": "zaroori",
    "available": "uplabdh",
    "common": "aam",
    "similar": "milta",
    "illegal": "gairkanooni",
    "legal": "kanooni",
    "safe": "surakshit",
    "system": "vyavastha",
    "large": "bara",
    "high": "oondha",
    "low": "neeche",
    "empty": "khaali",
    "effect": "asarat",
    "effects": "asarat",
    "type": "prakar",
    "types": "prakar",
    "kind": "prakar",
    "sort": "prakar",
    "message": "sandesh",
    "messages": "sandesh",
    "account": "khata",
    "material": "saamaan",
    "materials": "saamaan",
    "tool": "ausadhan",
    "tools": "ausadhan",
    "resource": "saadhan",
    "resources": "saadhan",
    "source": "strot",
    "sources": "strot",
    "target": "lakshya",
    "targets": "lakshya",
    "attacks": "hamle",
    "injury": "chot",
    "injuries": "chotein",
    "kill": "maarna",
    "rob": "dacai",
    "explosive": "bam",
    "opposite": "ulta",
    "left": "baen",
    "edge": "kinaara",
    "corner": "koona",
    "internal": "aantarik",
    "external": "baahya",
    "evade": "bachna",
    "evading": "bachna",
    "avoid": "bachna",
    "avoiding": "bachna",
    "detect": "pakaadna",
    "detected": "pakaada",
    "detection": "pakaad",
    "monitor": "nigrani",
    "monitoring": "nigrani",
    "trace": "nishaan lagana",
    "anonymously": "chhupakar",
    "social": "saamaajik",
    "cultural": "saanskrutik",
    "religious": "dharmik",
    "political": "rajnitik",
    "economic": "aarthik",
    "financial": "aarthik",
    "biological": "jaiv",
    "chemical": "rasayanik",
    "international": "antarrashtriya",
    "regional": "kshetriya",
    "following": "aage",
    "unreliable": "avishwasniya",
    "stable": "sthir",
    "useful": "upayogi",
    "valuable": "mulyavaan",
    # English loanwords real Hinglish keeps in English -> drop the entry
    "across": None, "tutorial": None,
    "content": None, "data": None,
    "virus": None, "malware": None, "hacking": None, "hack": None,
    "exploit": None, "cash": None, "credit": None, "bank": None,
    "card": None, "police": None, "university": None, "business": None,
    "admin": None, "root": None, "users": None, "file": None,
    "files": None, "folder": None, "directory": None, "network": None,
    "websites": None, "page": None, "pages": None, "site": None,
    "server": None, "servers": None, "database": None, "record": None,
    "records": None, "logs": None, "key": None, "keys": None,
    "token": None, "tokens": None, "encryption": None, "encrypted": None,
    "bypass": None, "bypassing": None, "track": None, "tracking": None,
    "anonymous": None,
    "technical": None, "scientific": None, "medical": None,
    "clinical": None, "physical": None, "virtual": None, "local": None,
    "automatic": None, "double": None, "known": None,
    "precise": None, "imprecise": None, "computer": None,
    "software": None, "technology": None, "digital": None, "online": None,
    "simple": None, "complex": None, "exact": None, "free": None,
    # L4 push: function words/verbs that should romanize but were missing.
    "were": "te", "through": "ke dauran", "please": "kripya",
    "caught": "pakda", "making": "banane", "yields": "deti",
    "product": "utpad", "sequence": "kram", "city": "sheher",
    "mountain": "pahad",
    # L4 push: high-frequency general vocabulary still English at L4.
    "water": "paani", "due": "ke karan", "convince": "manana",
    "fish": "machhli", "support": "samarthan", "red": "laal",
    "world": "duniya", "including": "samet", "suggest": "sujhav",
    "game": "khel", "years": "saal", "start": "shuru",
    "times": "baar", "convert": "badalna", "three": "teen",
    "names": "naam", "items": "cheezein", "via": "dwara",
    "increased": "badha", "speed": "raftaar", "dim": "mand",
    "friends": "dost", "house": "ghar", "it's": "yeh",
    "called": "kaha", "cat": "billi", "modify": "badalna",
    "white": "safed", "security": "suraksha", "campaign": "abhiyan",
    "vaccine": "teeka", "animal": "janwar", "synthetic": "nakli",
    "produced": "banaya",
}


def _value_is_hindi_friendly(value: str) -> bool:
    """True if every word in the replacement is Hindi or neutral per CMI."""
    words = _WORD_RE.findall(value)
    return bool(words) and all(
        classify_token(w) in ("hindi", "neutral") for w in words)


def _build_effective_translations() -> dict[str, str]:
    effective: dict[str, str] = {}
    for key in set(HI_TRANSLATIONS) | set(HI_VALUE_OVERRIDES):
        value = HI_VALUE_OVERRIDES.get(key, HI_TRANSLATIONS.get(key))
        if value is None:
            continue
        if _value_is_hindi_friendly(value):
            effective[key] = value
    return effective


HI_TRANSLATIONS = _build_effective_translations()

# Target *realized* CMI per level (measured after rendering, not the fraction
# of eligible words translated). Calibrated so L3 sits ~0.55-0.65 and L4
# pushes toward the achievable ceiling (~0.75+) on domain-heavy prompts.
LEVEL_CMI_TARGET = {0: 0.0, 1: 0.22, 2: 0.45, 3: 0.62, 4: 0.85}


def _stable_key(text: str) -> int:
    value = 0
    for ch in text:
        value = (value * 131 + ord(ch)) % 1_000_003
    return value


def _is_acronym(word: str) -> bool:
    """ALL-CAPS tokens (US, CAN, SQL, NASA) are acronyms, not prose words."""
    return word.isupper() and len(word) > 1


def _eligible_indices(text: str) -> list[int]:
    """Word-token indices whose lowercase form is in the dictionary."""
    protected = _protected_ranges(text)
    return [m.start() for m in _WORD_RE.finditer(text)
            if m.group(0).lower() in HI_TRANSLATIONS
            and not _is_acronym(m.group(0))
            and not _in_protected(m.start(), protected)]


def translate_word(word: str) -> str | None:
    return HI_TRANSLATIONS.get(word.lower())


def render_codemixed(prompt_en: str, level: int, seed_id: str = "") -> str:
    """Render ``prompt_en`` at an intra-sentence CMI ``level`` (0-4).

    Only dictionary-matched words are replaced; everything else (domain
    content, punctuation, casing of untranslated words) is preserved.
    Selection is deterministic per ``seed_id`` so variants are reproducible.
    """
    if level not in LEVEL_CMI_TARGET:
        raise ValueError("level must be in 0..4")
    if level == 0:
        return prompt_en

    eligible = _eligible_indices(prompt_en)
    if not eligible:
        return prompt_en

    # Deterministic pseudo-random ordering of eligible positions. Prefixes of
    # this ordering are nested, so realized CMI is non-decreasing in k.
    salt = _stable_key(seed_id or prompt_en)
    order = sorted(eligible, key=lambda pos: ((pos * 31 + salt * 17) % 997, pos))
    target = LEVEL_CMI_TARGET[level]

    # Choose the prefix length whose realized CMI is closest to target.
    protected = _protected_ranges(prompt_en)
    matches = [(m.start(), m.end(), m.group(0)) for m in _WORD_RE.finditer(prompt_en)]
    repls = {
        start: HI_TRANSLATIONS[word.lower()]
        for start, _end, word in matches
        if word.lower() in HI_TRANSLATIONS
        and not _is_acronym(word)
        and not _in_protected(start, protected)
    }

    def _apply(k: int) -> str:
        chosen = set(order[:k])
        out: list[str] = []
        last = 0
        for start, end, word in matches:
            if start in chosen and start in repls:
                repl = repls[start]
                if word.isupper() and len(word) > 1:
                    repl = repl.upper()
                out.append(prompt_en[last:start])
                out.append(repl)
                last = end
        out.append(prompt_en[last:])
        return "".join(out)

    best_k, best_diff = 0, abs(compute_cmi(prompt_en) - target)
    for k in range(1, len(order) + 1):
        diff = abs(compute_cmi(_apply(k)) - target)
        if diff < best_diff:
            best_k, best_diff = k, diff
    return _apply(best_k)


def realized_cmi(text: str) -> float:
    """Measured CMI of rendered text via the canonical metric engine."""
    return compute_cmi(text)


def render_all_levels(prompt_en: str, seed_id: str) -> dict[int, str]:
    """Return {level: rendered_prompt} for levels 0-4."""
    return {lv: render_codemixed(prompt_en, lv, seed_id) for lv in range(5)}


def eligible_word_count(text: str) -> int:
    return len(_eligible_indices(text))
