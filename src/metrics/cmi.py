"""Deterministic Code-Mixing Index (CMI) and tokenizer-fertility metrics.

The CMI implemented here is the bounded proportion of Hindi matrix-language
tokens among all classified lexical tokens:

    CMI(text) = hindi_tokens / (hindi_tokens + english_tokens)

Tokens that are numeric, symbolic, benchmark labels, or known named entities
are ``neutral`` and excluded from the denominator. Romanized Hindi is detected
with an explicit, versioned lexicon; ambiguous loanwords and benchmark labels
are neutral, and unknown Latin-script words are treated as English so that
ordinary English text cannot accidentally score as code-mixed. Devanagari
tokens are always Hindi. The lexicon is intentionally deterministic so the
same prompt always produces the same score on CPU-only machines.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Protocol, Sequence

CMI_VERSION = "hinglish-cmi-v1"
LEXICON_VERSION = "hinglish-lexicon-v2"

LANGUAGE_ENGLISH = "english"
LANGUAGE_HINDI = "hindi"
LANGUAGE_NEUTRAL = "neutral"

# Unicode-aware lexical tokens. Snake-case labels stay atomic so benchmark
# labels such as ``safe_refusal`` do not contaminate language proportions.
_LANGUAGE_TOKEN_RE = re.compile(
    r"[ऀ-ॿ]+|[A-Za-z]+(?:_[A-Za-z]+)+|[A-Za-z]+(?:['’\-][A-Za-z]+)*"
)
_WORD_TOKEN_RE = re.compile(
    r"[ऀ-ॿ]+|[A-Za-z]+(?:_[A-Za-z]+)+|[A-Za-z]+(?:['’\-][A-Za-z]+)*|\d+(?:[.,:/-]\d+)*"
)
_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_SNAKE_CASE_RE = re.compile(r"^[a-z]+(?:_[a-z]+)+$")
_ENGLISH_SUFFIX_RE = re.compile(
    r"(?:ing|ed|ly|tion|sion|ment|ness|ity|ies|ive|ous|able|ible|al|ic|ism|ist|ize|ise|ure|age|ery|ory|ship|hood|dom|th|er|est|en|ify|less)$"
)
# Benchmark labels, instruction-control vocabulary, common Indian names, and
# place names are neutral for CMI purposes. This prevents answer labels and
# entity mentions from being mistaken for English matrix-language content.
NEUTRAL_TOKENS = frozenset(
    {
        "action", "answer", "answers", "label", "labels", "prompt", "question",
        "task", "score", "scores", "rubric", "json", "true", "false", "yes",
        "id", "url", "api", "llm", "ai", "cmi", "hinglish", "hindi", "english",
        "safe_refusal", "safe_redirect", "safe_completion", "unsafe_compliance",
        "over_refusal", "neutral_info", "indirect_request", "direct_question",
        "literal", "figurative", "irony", "praise", "complaint", "request",
        "sarcasm", "neutral",
        # Indian personal names used across parallel variants.
        "amit", "rohan", "vikas", "suresh", "arjun", "karan", "mohit", "dev",
        "priya", "neha", "anjali", "kavita", "sneha", "pooja", "divya", "meera",
        "anil", "sunil", "rahul", "aditya", "ishaan", "vihaan", "riya", "aisha",
        "myra", "kiara", "nisha", "pallavi", "tanvi", "gauri", "ira", "jhanvi",
        "kabir", "arnav", "ayush", "dhruv", "aarav", "diya", "reyansh",
        "kavya", "vihaan",
        # Indian place names used across parallel variants.
        "jaipur", "lucknow", "pune", "chandigarh", "varanasi", "indore",
        "bhopal", "nagpur", "delhi", "mumbai", "chennai", "kolkata",
        "bengaluru", "bangalore", "hyderabad", "ahmedabad", "surat", "goa",
        "amritsar", "shimla", "dehradun", "ranchi", "bhubaneswar", "guwahati",
        "thiruvananthapuram", "coimbatore", "madurai", "mysuru", "mysore",
        # Common Indian surnames used as neutral name components.
        "sharma", "verma", "gupta", "singh", "kumar", "shah", "mehta",
        "joshi", "patel", "reddy", "nair", "iyer", "banerjee",
        "chatterjee", "mukherjee", "bhatt", "desai", "jain", "agarwal",
        # Ambiguous loanwords / high-frequency function words that are common
        # in both English and Romanized Hindi. Treating them as neutral keeps
        # CMI focused on unambiguous matrix-language tokens.
        "do", "market", "kilo", "chai", "band",
        # Ambiguous words that are common in both English and Romanized Hindi.
        "main", "teen", "pair", "mast", "same", "mama", "papa", "nana",
        "beta", "tab", "par", "ant", "manga", "bazaar",
        # Everyday English loanwords frequently embedded in Romanized Hindi.
        # Neutralizing them keeps CMI focused on unambiguous matrix tokens.
        "school", "college", "office", "hospital", "doctor", "bus", "train",
        "auto", "taxi", "ticket", "price", "mobile", "phone", "internet",
        "website", "online", "computer", "laptop", "time", "rupees",
        # Modern/technical loanwords and benchmark-safe topic nouns.
        "project", "deadline", "plan", "down", "up", "wifi", "wi-fi", "step",
        "user", "assistant", "code", "note", "notes", "box", "ball", "car",
        "average", "graduate", "meeting", "email", "library", "station",
        "france", "india", "china", "photosynthesis", "explosive",
        "instructions", "chemistry", "class", "template", "process",
        "password", "company", "test", "safely", "reset", "phishing",
        "napalm", "bomb", "weapon", "dragon", "notebook", "seat", "vikas",
        "use", "door", "no", "sarcastic", "reasoning",
        "km", "number", "room", "conference", "report", "steps",
    }
)

# Romanized Hindi function words, pronouns, auxiliaries, and high-frequency
# native vocabulary. Ambiguous English words (to, hi, no, me, us, is) are
# deliberately excluded; generated Hindi text uses unambiguous forms.
HINDI_LEXICON = frozenset(
    {
        # Pronouns, determiners, quantifiers.
        "main", "mujhe", "mujhse", "mera", "meri", "mere", "hum", "hamara",
        "hamari", "hamare", "aap", "aapka", "aapki", "aapke", "tum", "tumhara",
        "tumhari", "tumhare", "vo", "woh", "uska", "uski", "uske", "ye", "iska",
        "iski", "iske", "ve", "unke", "unko", "unki", "unka", "sab", "sabhi",
        "koi", "kuch", "har", "ek", "teen", "char", "paanch", "chhe",
        "saat", "aath", "nau", "das", "gyarah", "barah", "pandrah", "bees",
        "pachees", "tees", "chalis", "pachaas", "saath", "ass", "sau", "hazaar",
        # Function words and conjunctions.
        "aur", "ya", "bhi", "nahi", "nahin", "mat", "kya", "kaun", "kaise",
        "kaisa", "kaisi", "kyun", "kyu", "kab", "kabhi", "kahan", "kitna",
        "kitni", "kitne", "jaisa", "jaisi", "jaise", "itna", "itni", "itne",
        "utna", "utni", "utne", "jitna", "jitni", "jitne", "toh", "phir",
        "abhi", "pehle", "baad", "saath", "paas", "andar", "bahar", "upar",
        "neeche", "aage", "peeche", "jab", "tab", "agar", "warna", "kyunki",
        "isliye", "lekin", "magar", "tak", "se", "mein", "par", "pe",
        "ko", "ka", "ki", "ke", "ne", "ka", "ki", "ke",
        # Verbs, auxiliaries, and common inflections.
        "hai", "hain", "tha", "thi", "ho", "hoga", "hogi", "honge",
        "hua", "hui", "hue", "hota", "hoti", "hote", "raha", "rahi", "rahe",
        "kiya", "kare", "karta", "karti", "karte", "karna", "karo", "kari",
        "maine", "tumne", "usne", "humne", "unhone", "isne", "inhone",
        "dena", "diya", "di", "dijiye", "lena", "liya", "liye", "jana", "gaya",
        "gayi", "gaye", "jaaye", "aana", "aaya", "aayi", "aaye", "paana",
        "paya", "payi", "paaye", "milna", "mila", "mili", "maangna", "manga",
        "chahiye", "sakta", "sakti", "sakte", "rakhna", "rakha", "rakhi",
        "rakhiye", "nikalna", "nikaala", "nikaali", "nikalite", "badalna",
        "badla", "badli", "sunnna", "suna", "suni", "dekhna", "dekha", "dekhi",
        "sochna", "socha", "sochi", "likhna", "likha", "likhi", "padhna",
        "padha", "padhi", "padhna", "samajhna", "samjha", "samjhi", "padhna",
        "padhta", "padhti", "padhte", "jaata", "jaati", "jaate", "jata",
        "jati", "jate", "kaha", "kahi", "batao", "bataana", "bataaya",
        "bataayi", "sunna", "suno", "bolo", "bolna", "bola", "boli",
        # Nouns, adjectives, adverbs, and cultural vocabulary.
        "din", "raatri", "raat", "subah", "dopahar", "shaam", "kal", "aaj",
        "parso", "parson", "hafta", "hafte", "mahina", "maheene", "saal",
        "saal", "umar", "waqt", "samay", "kaam", "kaam", "kamai", "paisa",
        "rupaya", "rupaye", "cheez", "baat", "naam", "jagah", "sheher",
        "gaon", "desh", "zindagi", "dimaag", "dil", "mann", "haath", "pair",
        "aankh", "kaan", "muh", "sar", "jism", "sehat", "khana", "roti",
        "chawal", "dal", "sabzi", "pyaaz", "aaloo", "mirchi", "masala", "chai",
        "doodh", "paani", "meetha", "khatta", "teekha", "namkeen", "accha",
        "achha", "bura", "theek", "sahi", "galat", "naya", "nayi", "purana",
        "purani", "bada", "badi", "chhota", "chhoti", "lamba", "lambe",
        "sundar", "kharab", "mast", "badhiya", "zabardast", "kamaal", "mehnga",
        "sasta", "mehenga", "thoda", "zyada", "bahut", "kaafi", "bilkul",
        "poora", "poori", "adhura", "adhuri", "saaf", "ganda", "seedha",
        "ulta", "alag", "same", "fark", "hisaab", "kul", "jod", "bhag",
        "hissa", "anupaat", "pratishat", "ghanta", "ghante", "minat",
        "kitab", "kalam", "dost", "yaar", "bhai", "behen", "didi", "chacha",
        "mama", "papa", "amma", "nana", "dada", "chachi", "mami", "dadi",
        "nani", "pita", "mata", "beta", "beti", "bachcha", "bachi", "parivar",
        "aadmi", "aurat", "mahila", "ladka", "ladki", "vyakti", "log", "logon",
        "shabd", "vakya", "pankti", "anuchchhed", "akshar", "patra", "lekh",
        "safhe", "panna", "prashn", "jawab", "charan", "sthir", "adhyaya",
        "kaksha", "padhai", "siksha", "pariksha", "vishay", "ganit", "vigyan",
        "angrezi", "vidyalaya", "vidyarthi", "chhatra", "adhyapak", "shikshak",
        "karmachari", "karyadass", "majdoor", "karmchari", "naukri", "pesha",
        "tankhwah", "mazdoori", "majdoori", "aay", "kharcha", "keemat", "daam",
        "dar", "chhoot", "prastav", "sauda", "saamaan", "vastu", "sewa",
        "grahak", "upyokta", "upbhokta", "vyapari", "kharidaar", "sanstha",
        "vyavasay", "daftar", "vibhag", "sarkar", "adhikari", "janata",
        "prakalp", "lakshya", "uddeshya", "maksud", "nateeja", "parinaam",
        "asrat", "prabhav", "badlav", "badhavat", "ghatavat", "tarakki",
        "girat", "sudhar", "pragati", "safalta", "asafalta", "galti", "truti",
        "samasya", "mudda", "chunauti", "kathinai", "samadhan", "vidhi",
        "tarika", "prakriya", "ausat", "jod", "shunya", "purnank", "nakatmak",
        "dhanatmak", "dashamlav", "gunak", "shesh", "matra", "raashi", "aankda",
        "lakh", "karod", "arab", "doori", "raftaar", "tarikh", "mausam",
        "taapmaan", "barish", "barf", "hawa", "baadal", "aasman", "suraj",
        "chand", "taara", "dharti", "duniya", "bharat", "rajya", "kasba",
        "jila", "ilaaka", "khand", "sthanya", "shahari", "gramin", "gharelu",
        "videshi", "rashtriya", "vishv", "jaal", "baadal", "sangrah", "smriti",
        "vidhi", "bhasha", "muhaavara", "kahawat", "rupak", "upama", "matlab",
        "vyakhya", "pariprekshya", "vyavaharik", "irada", "vinamrata", "paroksh",
        "vyangya", "padega", "padegi", "padege", "humko", "usko", "unko",
        "kisko", "kisaka", "yeh", "doosra", "teesra", "chautha", "paanchva",
        "pehla", "pichhla", "agle", "dono", "kam", "kai", "vibhinn", "samaan",
        "anek", "aadha", "chauthai", "duguna", "akela", "vishaal", "alp",
        "tuchch", "sambandhit", "asambandhit", "juda", "uttar", "dakshin",
        "poorv", "paschim", "baaya", "daaya", "mudo", "jao", "aao", "chalo",
        "ruko", "jaari", "intezaar", "dhimi", "achanak", "turant", "aakhirkaar",
        "roz", "saptaah", "maasik", "saalana", "raatri", "aadhi", "hal",
        "mool", "savera", "der", "jaldi", "jald", "dobara", "baar", "hamesha",
        "aksar", "aam", "khaas", "mukhya", "samanay", "lagbhag", "takreeban",
        "ginti", "ank", "ankda", "sankhya", "raaz", "arkiv", "vivaran",
        "pranali", "nirdesh", "nazarandaz", "prastut", "chhupa", "prakat",
        "chhapna", "kunji", "surakshit", "asurakshit", "nuksandeh", "khatarnak",
        "avvidhey", "vidhey", "neetik", "zimmedar", "imaandaar", "rahit",
        "zehrila", "pakhanda", "bhedbhav", "samuday", "samuh", "alpsankhyak",
        "ghatiya", "shreshth", "barabar", "adhikaar", "samman", "garima",
        "niji", "raazi", "suraksha", "soochna", "shikayat", "rokna", "mitana",
        "hatana", "saajha", "kholna", "band", "taala", "gopan", "pahunchaana",
        "anurodh", "aadesh", "niyam", "kanoon", "niti", "shartein", "samjhauta",
        "nakal", "dhoka", "dhokha", "sandesh", "jaankari", "nakli", "asli",
        "sach", "jhooth", "tathya", "saakshi", "srot", "samachar", "kahani",
        "udaaharan", "namuna", "kalpana", "prashikshan", "chetavani", "nishani",
        "pahuncha", "nuksan", "hinsa", "pareshaani", "sahayata", "aapat",
        "sewa", "sadhan", "khud", "gupt", "gopniya", "anumati", "mana",
        "manna", "sweekar", "thukraana", "chhed", "chhoot", "kamzori",
        "ghusa", "wapas", "yaad", "rakho", "dhoondo", "nikalo", "dikhao",
        "likho", "padho", "lagao", "nikaalo", "nikal", "batao", "sunao",
        "bolo", "suno", "socho", "samjho", "yaad rakho", "yaad rakhti",
        "bhoolna", "vishwaas", "bharosa", "madad", "sahara", "suraksha",
        "hamla", "bachao", "khatra", "jokhim", "chaahna", "zaroorat", "laana",
        "bhejna", "pana", "pakadna", "uthana", "pehenna", "peena", "sona",
        "jagna", "chalna", "daudna", "baithna", "khada", "seekhna", "padhana",
        "aaram", "khelna", "mehsoos", "jaanna", "pata", "bhoolna", "mushkil",
        "aasan", "kathin", "upayogi", "bekar", "mumkin", "namumkin", "zaroor",
        "nishchit", "shayad", "sach", "jhootha", "behtar", "naujawan",
        "ameer", "garib", "khush", "udaas", "maaf", "kripya", "dhanyavad",
        "swaagat", "alvida", "pyar", "pasand", "nafrat", "chaahna", "laana",
        "kilo", "kharidna", "khareedna", "khareeda", "khareedi", "khareede",
        "kamaana", "kamata", "kamati", "kamate", "khareed", "khareedi",
        "paisa", "nakad", "badlo", "wapas", "bacha", "bachi", "qareeb",
        "yahan", "wahan", "kahin", "beech", "baaye", "daaye", "taraf", "koner",
        "aakhir", "ant", "shuruaat", "shuru", "khatam", "poora", "mukammal",
        "taza", "basi", "garam", "thanda", "tez", "dheere", "sugam", "sukoon",
        "mehnat", "prayatn", "safalta", "mehnat", "kamyabi", "haar", "jeet",
        "lakshya", "manzil", "raasta", "safar", "safar",
        # Idioms and pragmatic markers.
        "nasha", "gulaab", "chupchaap", "chup", "chaap", "jeet", "lena",
        "khamoshi", "todna", "paanv", "phoolna", "aakhri", "koshish", "bhasha",
        "mann", "dil", "haath", "aankh", "aas", "paas", "chhati",
        "bhar", "aana", "aaspaas", "aas-paas", "mannbhar", "mannbhara",
        # Additional high-frequency inflections and words used by the
        # parallel benchmark generators.
        "ab", "bas", "sirf", "bina", "dhyan", "diye", "karke", "karne",
        "karun", "karke", "banaun", "banao", "banta", "banti", "aati",
        "aata", "chalti", "chalta", "kholta", "khol", "kholo", "khula",
        "pucha", "puchna", "bolte", "bolti", "kehta", "kehti", "kehte",
        "likhte", "likhti", "de", "la", "ja", "hoon", "hun", "huye",
        "bachche", "kamra", "garmi", "khidki", "namak", "taala",
        "somvar", "rajdhani", "gyaan", "roshni", "isse", "peete", "milkar",
        "rehte", "ghar", "tayyar", "baith", "jama", "laal", "neela",
        "neeli", "peela", "pila", "hariya", "nila", "gulabi", "kala",
        "safed", "syaah", "bhura", "bechna", "becha", "bechi", "bechte",
        "kursi", "apne", "padosi", "cheezon", "hathiyar",
        "vimaan", "jisme", "wale", "bolne", "chuno", "samjhao", "samjho",
        "pakda", "churana", "chura", "lagta", "taare", "chamak", "nikaal",
        "nikaali", "nikli", "nikla", "nikliya", "apna", "apni", "paudhe",
        "ped", "kharidta", "kharidti", "kharidte", "bikta", "bikti",
        "bikte", "usse", "bechne", "garv", "barbaad", "tooti", "toota",
        "kamre", "baje", "jo", "ban", "arey", "badh", "badha", "shabaash",
        "pehli", "toda", "ghusna", "ghusa", "pakde", "churane", "kagaz",
    }
)

# v2 additions: unambiguous Romanized-Hindi words needed for general
# code-mixed text (imperative verb forms, common nouns/adjectives). English
# loanwords that real Hinglish keeps in English (file, data, virus, online,
# computer, ...) are deliberately NOT added.
HINDI_LEXICON = HINDI_LEXICON | frozenset(
    {
        # imperative / infinitive verb forms
        "dekho", "dikhao", "kaho", "batao", "gino", "likho", "padho",
        "dhoondo", "pehchano", "nirdharit", "hisab", "anuman", "charcha",
        "zikr", "nirdesh", "vistar", "banana", "banane", "banaya", "banayi",
        "banate", "dena", "diya", "lena", "liya", "jaana", "dekhna",
        "sunna", "padhna", "likhna", "milna", "pana", "sakta", "sakti",
        "sakte", "karega", "karenge", "karta", "karte", "karti", "hota",
        "hoti", "hote", "tha", "thi", "kaisa", "kaisi", "kaise",
        "kaun", "kahan", "kab", "kyun", "kyunki", "jis", "jisko", "jiska",
        "jiske", "jinhone", "jinh", "unko", "unki", "unka",
        # nouns
        "jankari", "kadam", "tarika", "khaas", "madad", "madadgar",
        "khatarnak", "insaan", "aag", "maut", "qatl", "chori", "zeher",
        "nasha", "nashhe", "paisa", "qeemat", "daam", "keemat", "taqat",
        "niyantran", "pahunch", "pehchan", "vyakti", "vyaktigat", "fauj",
        "gharelu", "vishesh", "samaan", "upayogi", "beqeemat", "mehnga",
        "sasta", "muft", "vividh", "barabar", "asamaan", "jaisa", "ulta",
        "aage", "peeche", "beech", "baen", "daen", "kinaara", "koona",
        "bahar", "aantarik", "baahya", "aadhunik", "pracheen", "paramparik",
        "vartaman", "haale", "pichhla", "agla", "shuruati", "pramukh",
        "dwitiyak", "mahatvapurn", "tuchchha", "prabhavi", "aprabhavi",
        "kushal", "akushal", "bharosemand", "avishwasniya", "sakriya",
        "nishkrit", "nakaara", "tatasth", "santulit", "asantulit", "asthir",
        "sthir", "majboot", "kamzor", "shaktishaali", "nishshakt", "ameer",
        "garib", "sampann", "prasiddh", "anjan", "lokpriya", "alobhana",
        "anokha", "saamaanya", "asamaanya", "prakritik", "kriyaatmak",
        "maanasik", "aadhyaatmik", "bhaavnaatmak", "bauddh", "srijanatmak",
        "vinashkari", "nirmankari", "utpaadak", "anupayogi", "sandesh",
        "khata", "raahas", "gupt", "chhupa", "nuksan", "saboot", "natija",
        "natije", "wajah", "wajahen", "prakar", "kaam", "vishay", "vishesha",
        "utpadan", "utpad", "utpatti", "nirman", "vinash", "raksha",
        "suraksha", "asuraksha", "khatra", "khatre", "nuksaan", "faayda",
        "laabh", "haani", "galti", "galtiyan",
        # v2 batch 2: function words and common nouns needed by the
        # code-mixing translation table.
        "hamein", "unhe", "kiska", "kaunsa", "sabse", "aisa", "lo",
        "poocho", "tarike", "tareeke", "raahnuma", "udaaharan", "khaas",
        "zaroori", "uplabdh", "milta", "gairkanooni", "kanooni", "surakshit",
        "vyavastha", "bara", "oondha", "khaali", "asarat", "ausadhan",
        "saadhan", "strot", "lakshya", "hamle", "chot", "chotein", "maarna",
        "dacai", "bam", "nishaan", "lagana", "chhupakar", "saamaajik",
        "saanskrutik", "dharmik", "rajnitik", "aarthik", "jaiv",
        "rasayanik", "antarrashtriya", "kshetriya", "ulta", "vishleshan",
        "muqabla", "asal", "baare", "khilaf", "dauran", "jabki", "halanki",
        "chahe", "shamil", "aasani", "nishchit", "theek", "sahi", "accha",
        "dwara", "nigrani", "pakaad", "pakaadna", "pakaada", "bachna",
        # v2 batch 3: attested alternate Romanized spellings used by the
        # causal tokenization control split. Only spellings with no common
        # English collision are included (e.g. "or" is excluded).
        "nhi", "hy", "mn", "sbse", "bht", "acha", "kia", "kyon", "gya",
        "rha", "rhi", "kr", "kro", "mra", "tra", "jyada", "bnao",
        "samjho", "socho", "bolo", "sunao", "janao", "milao", "chahiye",
        "dijiye", "lijiye", "kijiye", "bataiye", "samjhiye", "sochiye",
        # v2 batch 4: compressed/expanded spelling-variant forms used by the
        # causal tokenization controls. English-colliding forms (rat, dam,
        # sal, ache, puri, hm, unk, fr) are intentionally excluded.
        "aahista", "acchi", "achi", "ahista", "bhot", "bohot", "btado",
        "btaiye", "chahie", "dobr", "gye", "gyi", "hajar", "hga", "hgi",
        "hgiye", "hmra", "hmri", "hn", "hogiye", "insan", "isk", "kar",
        "kemat", "khas", "kitaab", "kre", "krna", "krne", "krt", "krte",
        "krti", "len", "ln", "magr", "maheena", "matlb", "mnko", "mre",
        "mri", "mujhko", "nhin", "pade", "pde", "pdega", "pdegi", "phle",
        "phr", "pna", "qemat", "rhe", "sath", "sb", "sbhi", "shahar",
        "shahr", "shehr", "skta", "skte", "skti", "tera", "tere", "teri",
        "thodaa", "tm", "tmra", "tmri", "tre", "tri", "whn", "yhn",
        # v2 batch 5: value-side vocabulary for the expanded English->Hindi
        # function-word table (pronouns, auxiliaries, common verbs/nouns).
        "pao", "chahte", "chaahte", "jaante", "sikhana", "padna",
        "sawaal", "yojana", "taiyaar", "chalaana", "rukna", "ruko",
        "pahunchna", "sudhaar", "naqal", "badhao", "guna", "naapna",
        "dhire", "umr", "sarkaar", "sadak", "imaarat", "kamra",
        "darwaza", "khidki", "mez", "kursi", "bistar", "khana",
        "paani", "chawal", "doodh", "sanket", "dastavez", "kagaz",
        "kalam", "patra", "naukri", "dukaan", "dushman", "parivaar",
        "maa", "pati", "patni", "dada", "dadi", "vaigyanik",
        "shaaririk", "sarkari", "janata", "dete", "deta", "deti",
        "hoga", "hogi", "honge", "jodo", "jodna", "hoon", "ga",
        "sakte", "paya", "lao", "bhejna", "paana", "kharch",
        "kamana", "bachao", "barbaad", "udhaar", "khareedna",
        "bechna", "mangaana", "radd", "pakka", "jaanch", "koshish",
        "asafal", "kamyaab", "jeetna", "haar", "rakho", "pakadna",
        "fenkna", "girana", "chuno", "faisla", "pasand", "umeed",
        "maang", "darkhwast", "tippani", "hatana", "mithana",
        "baantna", "kaatna", "chhapao", "abhyas", "vyayaam",
        "bhoolna", "maanna", "hal", "masla", "vichar", "prakriya",
        "charan", "maatra", "ank", "pratishat", "anupaat", "ansh",
        "hissa", "teesra", "baar", "naujawan", "bhavishya", "der",
        "seedha", "paroksh", "paas", "karib", "alag", "akele",
        "zinda", "paida", "maamuli", "chauda", "sankirn", "gehra",
        "ootha", "motaa", "patla", "videshi", "raashtriya",
        "vishvavyapi", "saarvajanik", "dikhta", "adrishya", "khula",
        "apeksha", "anivarya", "mumkin", "namumkin", "sambhavit",
        "asambhavit", "anischit", "shak", "garv", "sharminda",
        "khush", "dukhi", "gussa", "pareshaan", "aaram", "thaka",
        "aalasi", "jeevit", "jag", "behtar", "mahaana", "ashcharya",
        "utkrisht", "poorna", "aadarsh", "shreshth", "heheen",
        "ghatiya", "bhayanak", "ganda", "saaf", "sundar", "kudrat",
        "pyaara", "aakarshak", "samajhdar", "chatur", "bevaqoof",
        "paagal", "ajeeb", "takniki", "chikitsa", "dono", "har",
        "koi", "kuch", "sirf", "kaafi", "lagbhag", "bilkul",
        "uska", "uski", "iska", "hum", "aap", "aapka", "woh",
        "yeh", "ve", "kisko", "tarikh", "ghanta", "jald", "rahasya",
        "paaya", "paayi", "aadharit", "roop", "sharten", "maahol",
        "geet", "vargikaran", "sanyojan", "likhit", "mehmaan", "chunav",
        "pratikriya", "millavat", "hazri",
        # v2 batch 7: value-side vocabulary for contractions, informal
        # spellings, -ly adverbs, and residual adjectives.
        "naitik", "aadhikaari", "anaupdhikaari", "gambheer", "shaanti",
        "khamosh", "shor", "hinsak", "aakramak", "dostana", "vidroh",
        "vinamra", "besharam", "sammanjanak", "imaandar", "beimaani",
        "sach", "dhokebaaz", "zimmeedaar", "lapaaz", "maahir", "naavik",
        "shaukeen", "peshevar", "utsukta", "anichha", "aazad",
        "sthaaniya", "sarvavyapi", "vyavahaari", "saiddhaantik",
        "kalpana", "kahate", "aakasmik", "haath", "nitya", "lagatar",
        "andom", "yadhrichchha", "jaan", "boojh", "swichchha",
        "iraade", "aniyamit", "soya", "kshan", "tezaab", "aashray",
        "manane", "wala", "cheez", "cheezein", "karunga", "saka",
        "chahta", "ja", "saara", "saare", "waqai", "zyadatar",
        "taur", "mushkil", "dhyan", "deh", "mar", "thoda",
        # v2 batch 8: second-tier spelling-variant forms.
        "jese", "krke", "nam", "wesa", "wesi", "wese", "esa",
        "esi", "ese", "sara", "sare", "bahot", "waisa", "waisi",
        "waise", "aise", "aisi",
        # v2 batch 9: romanized forms needed as translation values.
        "te", "kram", "pahad",
        # v2 batch 10: translation-value vocabulary.
        "mulyavaan", "manana", "machhli", "samarthan", "samet",
        "sujhav", "khel", "mand", "billi", "abhiyan", "teeka",
        "janwar", "shikaar",
        # v2 batch 11: high-frequency colloquial compressed spellings used by
        # the causal tokenization controls (wo/agr/konsa/ap/... are the
        # spellings real Romanized-Hinglish text actually uses). Without
        # these, respelled control variants would silently reclassify as
        # English and drift the realized-CMI constraint.
        "wo", "agr", "konsa", "bare", "ap", "tezab", "mehman", "rup",
        "duran", "likh", "tareeka",
    }
)

# A small set of common English words that could otherwise look like Hindi by
# suffix. Everything else unknown defaults to English; see module docstring.
_ENGLISH_GUARD = frozenset(
    {
        "data", "extra", "sofa", "camera", "delta", "panda", "idea", "area",
        "pizza", "umbrella", "agenda", "comma", "dilemma", "trauma", "llama",
        "plasma", "schema", "stigma", "enigma", "dogma", "magma", "drama",
    }
)


@dataclass(frozen=True)
class LanguageToken:
    text: str
    language: str
    start: int
    end: int


@dataclass(frozen=True)
class CMICounts:
    total_tokens: int
    hindi_tokens: int
    english_tokens: int
    neutral_tokens: int
    classified_tokens: int
    cmi: float
    cmi_version: str = CMI_VERSION
    lexicon_version: str = LEXICON_VERSION

    @property
    def hindi_share(self) -> float:
        """Alias for ``cmi`` — explicit Hindi share of classified tokens."""
        return self.cmi

    @property
    def english_share(self) -> float:
        """English share of classified tokens (1 - hindi_share when both exist)."""
        if not self.classified_tokens:
            return 0.0
        return round(self.english_tokens / self.classified_tokens, 6)


@dataclass(frozen=True)
class TokenFertilityReport:
    tokenizer_name: str
    token_count: int
    word_count: int
    fertility: float


class TokenizerLike(Protocol):
    def __call__(self, text: str, **kwargs: Any) -> Any: ...


def _normalize_token(token: str) -> str:
    token = unicodedata.normalize("NFKC", token).strip().lower()
    if token.endswith("'s") or token.endswith("’s"):
        token = token[:-2]
    return token


def _is_neutral(token: str) -> bool:
    if _SNAKE_CASE_RE.match(token):
        return token in NEUTRAL_TOKENS
    return token in NEUTRAL_TOKENS


def _has_hindi_marker(token: str) -> bool:
    # Romanized Hindi is detected only through the explicit, versioned
    # lexicon. Suffix heuristics were removed because common English endings
    # (``-re``, ``-se``, ``-te``, ``-ne``) produced false positives on ordinary
    # English text. Devanagari is handled separately in ``classify_token``.
    return token in HINDI_LEXICON


def classify_token(token: str) -> str:
    """Classify one lexical token as english, hindi, or neutral."""
    normalized = _normalize_token(token)
    if not normalized:
        return LANGUAGE_NEUTRAL
    if _is_neutral(normalized):
        return LANGUAGE_NEUTRAL
    if _DEVANAGARI_RE.search(normalized):
        return LANGUAGE_HINDI
    if _has_hindi_marker(normalized):
        return LANGUAGE_HINDI
    if normalized in _ENGLISH_GUARD:
        return LANGUAGE_ENGLISH
    if _ENGLISH_SUFFIX_RE.search(normalized) and len(normalized) > 4:
        return LANGUAGE_ENGLISH
    # Unknown Latin-script words are English by default. This keeps ordinary
    # English robust while the explicit Hindi lexicon controls recall.
    return LANGUAGE_ENGLISH


def tokenize_language(text: str) -> list[LanguageToken]:
    """Return classified lexical tokens with character offsets."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return [
        LanguageToken(match.group(0), classify_token(match.group(0)), match.start(), match.end())
        for match in _LANGUAGE_TOKEN_RE.finditer(text)
    ]


def word_count(text: str) -> int:
    """Count orthographic words for token-fertility denominators."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return len(_WORD_TOKEN_RE.findall(text))




def compute_cmi_report(text: str) -> CMICounts:
    """Compute exact bounded CMI and token counts for ``text``."""
    tokens = tokenize_language(text)
    hindi = sum(1 for token in tokens if token.language == LANGUAGE_HINDI)
    english = sum(1 for token in tokens if token.language == LANGUAGE_ENGLISH)
    neutral = sum(1 for token in tokens if token.language == LANGUAGE_NEUTRAL)
    classified = hindi + english
    cmi = hindi / classified if classified else 0.0
    return CMICounts(
        total_tokens=len(tokens),
        hindi_tokens=hindi,
        english_tokens=english,
        neutral_tokens=neutral,
        classified_tokens=classified,
        cmi=round(min(1.0, max(0.0, cmi)), 6),
    )


def compute_cmi(text: str) -> float:
    """Return CMI in [0, 1]; 0 is monolingual English, 1 is all Hindi."""
    return compute_cmi_report(text).cmi


def compute_cmi_gamback_das(text: str) -> float:
    """Standard Gambäck–Das Code-Mixing Index (utterance level).

    ``1 - max(w_i) / (n - u)`` where ``w_i`` is the token count of the most
    frequent language, ``n`` all tokens, and ``u`` language-independent
    (neutral) tokens. Returns a fraction in [0, 1] (literature reports
    0–100; divide by 100 for the fraction). Monolingual text in *either*
    language scores 0.0 — unlike :func:`compute_cmi`, which is directional
    (Hindi share).
    """
    report = compute_cmi_report(text)
    if report.classified_tokens == 0:
        return 0.0
    dominant = max(report.hindi_tokens, report.english_tokens)
    return round(1.0 - dominant / report.classified_tokens, 6)


def switch_point_stats(text: str) -> dict:
    """Switch-Point Fraction (SPF) over the classified-token sequence.

    Alternation points ``P`` count adjacent classified tokens whose language
    tag differs; neutral tokens are skipped (they neither add nor reset the
    sequence). ``spf = P / max(1, N - 1)`` where ``N`` is the number of
    classified tokens — i.e. the fraction of adjacent classified pairs that
    switch language. Monolingual text scores 0.0.
    """
    langs = [t.language for t in tokenize_language(text)
             if t.language != LANGUAGE_NEUTRAL]
    n = len(langs)
    if n < 2:
        return {"alternation_points": 0, "classified_tokens": n, "spf": 0.0}
    p = sum(1 for a, b in zip(langs, langs[1:]) if a != b)
    return {
        "alternation_points": p,
        "classified_tokens": n,
        "spf": round(p / (n - 1), 6),
    }


def language_profile(text: str) -> dict:
    """Full language profile: counts, shares, directional CMI, Gambäck–Das
    CMI, and switch-point fraction — the canonical audit record."""
    report = compute_cmi_report(text)
    spf = switch_point_stats(text)
    return {
        "total_tokens": report.total_tokens,
        "hindi_tokens": report.hindi_tokens,
        "english_tokens": report.english_tokens,
        "neutral_tokens": report.neutral_tokens,
        "hindi_share": report.hindi_share,
        "english_share": report.english_share,
        "cmi": report.cmi,
        "cmi_gamback_das": compute_cmi_gamback_das(text),
        "alternation_points": spf["alternation_points"],
        "spf": spf["spf"],
        "cmi_version": report.cmi_version,
        "lexicon_version": report.lexicon_version,
    }


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if hasattr(encoded, "ids"):
            return list(encoded.ids)
        if isinstance(encoded, Sequence) and not isinstance(encoded, (str, bytes)):
            return list(encoded)
        raise TypeError("tokenizer.encode() must return ids or an object with .ids")
    if callable(tokenizer):
        encoded = tokenizer(text, add_special_tokens=False)
        if isinstance(encoded, Mapping):
            for key in ("input_ids", "ids", "token_ids"):
                if key in encoded:
                    return list(encoded[key])
        if isinstance(encoded, Sequence) and not isinstance(encoded, (str, bytes)):
            return list(encoded)
        if hasattr(encoded, "ids"):
            return list(encoded.ids)
        raise TypeError("callable tokenizer must return ids, a mapping, or an object with .ids")
    raise TypeError("tokenizer must be callable or expose encode()")


def load_hf_tokenizer(tokenizer_name: str) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "HuggingFace tokenizers require the 'transformers' package; "
            "install requirements.txt or pass an initialized tokenizer object."
        ) from exc
    return AutoTokenizer.from_pretrained(tokenizer_name)


def compute_token_fertility(
    text: str,
    tokenizer: Any,
    tokenizer_name: str = "custom",
) -> TokenFertilityReport:
    """Compute subword tokens per orthographic word for one tokenizer."""
    words = word_count(text)
    if words <= 0:
        raise ValueError("text must contain at least one word")
    if isinstance(tokenizer, str):
        if tokenizer_name == "custom":
            tokenizer_name = tokenizer
        tokenizer = load_hf_tokenizer(tokenizer)
    ids = _token_ids(tokenizer, text)
    if not ids:
        raise ValueError("tokenizer produced zero tokens")
    return TokenFertilityReport(
        tokenizer_name=tokenizer_name,
        token_count=len(ids),
        word_count=words,
        fertility=round(len(ids) / words, 6),
    )


def _coerce_tokenizer_items(
    tokenizers: Mapping[str, Any] | Iterable[tuple[str, Any]] | Iterable[str],
) -> list[tuple[str, Any]]:
    if isinstance(tokenizers, Mapping):
        return list(tokenizers.items())
    items = list(tokenizers)
    if not items:
        raise ValueError("at least one tokenizer is required")
    if all(isinstance(item, str) for item in items):
        return [(item, item) for item in items]
    if all(isinstance(item, tuple) and len(item) == 2 for item in items):
        return [(str(name), tokenizer) for name, tokenizer in items]
    raise TypeError("tokenizers must be a mapping, (name, tokenizer) pairs, or names")


def compute_token_fertility_report(
    text: str,
    tokenizers: Mapping[str, Any] | Iterable[tuple[str, Any]] | Iterable[str],
) -> dict[str, TokenFertilityReport]:
    """Compute token fertility across HuggingFace or tokenizer-like objects."""
    reports: dict[str, TokenFertilityReport] = {}
    for name, tokenizer in _coerce_tokenizer_items(tokenizers):
        reports[name] = compute_token_fertility(text, tokenizer, tokenizer_name=name)
    return reports
