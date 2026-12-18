
import re

CRIMINAL_LAW_KEYWORDS = [
    "bns", "bnss", "bsa", "ipc", "crpc", "iea",
    "indian penal code",
    "bharatiya nyaya sanhita",
    "bharatiya nagarik suraksha sanhita",
    "bharatiya sakshya adhiniyam",
    "indian evidence act",
    "code of criminal procedure",
    "criminal law",
    "criminal laws",
    "criminal justice",
    "criminal procedure",
    "criminal case",
    "criminal court",
    "fir",
    "police",
    "arrest",
    "bail",
    "remand",
    "warrant",
    "summons",
    "investigation",
    "prosecution",
    "offence",
    "offense",
    "punishment",
    "sentence",
    "murder",
    "theft",
    "cheating",
    "rape",
    "assault",
    "robbery",
    "kidnapping",
    "extortion",
    "forgery",
    "cybercrime",
    "charge sheet",
    "chargesheet",
    "conviction",
    "acquittal",
    "trial",
    "evidence",
    "witness",
    "admissibility",
    "criminal intimidation",
    "ipc section",
    "crpc section",
    "bns section",
    "bnss section",
    "bsa section",
    "iea section"
]

OUT_OF_SCOPE_MESSAGE = (
    "I'm sorry, I can only help with questions related to Indian "
    "criminal laws and the legal documents in my knowledge base, "
    "including BNS, BNSS, BSA and the BPR&D handbook. "
    "I don't have access to information outside that scope."
)


def is_query_in_scope(question):

    if not isinstance(question, str) or not question.strip():
        return False

    query = re.sub(r"\s+", " ", question.lower()).strip()

    return any(
        re.search(
            rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])",
            query
        )
        for keyword in CRIMINAL_LAW_KEYWORDS
    )
