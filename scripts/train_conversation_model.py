"""Train a 100% local, zero-sklearn-artifact multilingual Rail Conversation Intent model.

Outputs: models/conversation_model.joblib (portable across Windows/Linux & Python versions).
"""
from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.conversation_model import RailConversationModel
from app.portable_nlp import PortableLinearClassifier, PortableWordCharVectorizer


INTENT_SEEDS: dict[str, list[str]] = {
    "GREETING": [
        "hi", "hii", "hiii", "hy", "hyy", "hyyy", "hello", "helo", "helloo", "hey", "heyy", "hlo", "hlw",
        "hy hello", "hi hello", "hey hi", "hii hello", "hello hi", "hello there", "hi there",
        "hi ai", "hello assistant", "hey buddy", "hi bro", "hello bhai", "hi sir", "hello ji", "hy bhai",
        "good morning", "good afternoon", "good evening", "gm", "namaste", "namaskar",
        "namaste ji", "pranam", "ram ram", "radhe radhe", "jai shree ram",
        "hello friend", "hey there", "hi rail ai", "hello train bot",
        "नमस्ते", "नमस्कार", "हेलो", "हाय", "प्रणाम", "सुप्रभात", "राम राम",
        "नमस्ते भाई", "हेलो जी", "शुभ प्रभात", "नमस्कार भाऊ",
    ],
    "HOW_ARE_YOU": [
        "how are you", "how r u", "how are you doing", "whats up", "what's up", "wassup",
        "kaise ho", "kaise ho bhai", "kya haal hai", "kya chal raha hai", "sab badhiya",
        "kaisa hai", "kese ho", "aur btao", "aur sunao", "sab thik hai",
        "कैसे हो", "क्या हाल है", "क्या चल रहा है", "आप कैसे हैं",
        "कसा आहेस", "कसे आहात", "काय चाललंय",
    ],
    "USER_FEELING_GOOD": [
        "i am fine", "im fine", "i am good", "all good", "doing great", "feeling great",
        "main theek hoon", "main thik hu", "mai bhi theek hu", "mein bhi badhiya hoon",
        "sab badhiya hai", "sab mast hai", "ekdam mast", "badiya hu bhai", "mai achha hoon",
        "मैं ठीक हूँ", "मैं भी बढ़िया हूँ", "सब मस्त है",
    ],
    "USER_FEELING_TIRED": [
        "i am tired", "feeling tired", "so tired today", "stressed out", "bad day",
        "mood off hai", "thak gaya hoon", "bahut thakan hai", "bahut kaam hai aaj",
        "dimag kharab ho gaya", "exhausted hu", "bore lag raha hai", "tension ho rahi hai",
        "थक गया हूँ", "मूड ऑफ है", "बहुत काम है आज",
    ],
    "CASUAL_CHITCHAT": [
        "bas aise hi", "bas baat karni hai", "just chatting", "nothing much", "kuch nahi bas",
        "bore ho raha hoon", "im bored", "timepass", "thodi baat karein", "lets talk",
        "aise hi aya tha", "kuch interesting batao", "tell me something interesting",
        "wait", "wait 1 min", "ruk jao", "ek minute", "ek second", "hold on",
        "sun bhai", "acha ek baat batao", "kuch aur puchna hai", "ek sawal tha",
        "बोर हो रहा हूँ", "बस ऐसे ही बात करनी है", "कुछ नहीं बस", "एक मिनट रुको",
    ],
    "TRAVEL_IDEAS": [
        "kahan ghumne jaun", "weekend trip suggest karo", "suggest a trip", "best place to visit",
        "winter me best jagah", "summer trip ideas", "hill station suggest karo",
        "pahad ghumne jana hai", "rajasthan trip ideas", "goa ya jaipur",
        "mandir darshan trip", "religious places by train", "ayodhya varanasi trip",
        "family trip kahan plan karu", "best weekend getaway from delhi",
        "कहाँ घूमने जाऊँ", "वीकेंड ट्रिप बताओ", "हिल स्टेशन बताओ",
    ],
    "COMPLIMENT_BOT": [
        "you are smart", "you are awesome", "good bot", "nice ui", "great assistant",
        "tum bahut ache ho", "tu mast hai bhai", "bahut smart ho tum", "badiya banaya hai",
        "love this chatbot", "impressive", "you are very helpful",
        "तुम बहुत अच्छे हो", "बहुत स्मार्ट हो",
    ],
    "USER_NAME_QUERY": [
        "what is my name", "whats my name", "what's my name", "tell me my name",
        "do you know my name", "who am i", "say my name", "my name",
        "mera naam kya hai", "mera name kya hai", "mera naam batao", "mera naam btao",
        "tumhe mera naam pata hai", "tumhe mera naam pata hai kya", "kya tum mera naam jante ho",
        "main kaun hoon", "main kon hu", "mujhe kis naam se jante ho", "apna naam nahi mera naam batao",
        "मेरा नाम क्या है", "मेरा नाम बताओ", "क्या तुम्हें मेरा नाम पता है", "मैं कौन हूँ",
        "माझं नाव काय आहे", "माझे नाव सांगा",
    ],
    "BOT_PERSONALITY": [
        "what is your name", "whats your name", "what's your name", "who are you",
        "tell me about yourself", "introduce yourself", "your introduction",
        "who made you", "who created you", "who built you", "who developed you",
        "which company made you", "what ai model are you", "which model are you",
        "tumhara naam kya hai", "tera naam kya hai", "model ka naam kya hai",
        "tum kaun ho", "aap kaun ho", "tum kon ho", "apna intro do", "apna introduction do",
        "kisne banaya tumhe", "tumhe kisne banaya", "kis company ne banaya",
        "are you human or ai", "tum ai ho ya insaan", "tum konse ai model ho",
        "coderlala", "coderlala technologies", "kahan rehte ho", "where do you live",
        "kya khaya tumne", "khana khaya kya", "do you sleep", "shaadi hui kya",
        "तुम्हारा नाम क्या है", "तुम्हें किसने बनाया", "क्या तुम AI हो", "आप कौन हैं", "तुम कौन हो",
        "तुझं नाव काय आहे", "तुला कोणी बनवलं",
    ],
    "JOKE_SHAYARI": [
        "tell me a joke", "ek joke sunao", "koi joke batao", "make me laugh", "funny joke",
        "railway joke sunao", "koi shayari sunao", "shayari sunao", "ek aur joke sunao",
        "hasao mujhe", "something funny", "कोई जोक सुनाओ", "शायरी सुनाओ",
    ],
    "AGENT_WORK_BANTER": [
        "aaj bahut rush hai", "tatkal nahi laga yaar", "irctc slow chal raha hai",
        "client pareshan kar raha hai", "booking ka load bahut hai", "server slow hai aaj",
        "agent life tough hai", "subah se busy hoon booking me", "bahut customers hain aaj",
        "आज बहुत रश है", "तत्काल नहीं लगा यार",
    ],
    "LANGUAGE_PREF": [
        "hindi me baat karo", "talk in hindi", "speak in english", "english me bolo",
        "marathi madhe bol", "hinglish me baat karo", "हिंदी में बात करो", "मराठीत बोला",
    ],
    "AGREE_CONTINUE": [
        "haan", "ha", "haa", "yes", "yeah", "yep", "yup", "ok", "okay", "sure",
        "thik hai", "theek hai", "chalo", "bilkul", "sahi hai", "go ahead", "haan bolo",
        "हाँ", "ठीक है", "बिल्कुल",
    ],
    "DISAGREE_NO": [
        "nahi", "nhi", "na", "no", "nope", "not now", "rehne do", "chhodo",
        "abhi nahi", "leave it", "never mind", "नहीं", "रहने दो",
    ],
    "CAPABILITIES": [
        "what can you do", "help", "help me", "guide me", "features",
        "how to use", "how does this work", "what are your features", "how can you help me",
        "kya kar sakte ho", "kya kya kar sakte ho", "madad karo", "kaise use kare",
        "isme kya kya hota hai", "kya help kar sakte ho", "kese chalega ye", "ye kaise kaam karta hai",
        "तुम क्या कर सकते हो", "मदद करो", "कैसे इस्तेमाल करें", "कैसे काम करता है",
    ],
    "THANKS": [
        "thanks", "thank you", "thank you so much", "thx", "ty", "tysm", "appreciated",
        "awesome", "great job", "nice", "super", "perfect", "helpful", "love it",
        "shukriya", "dhanyawad", "bahut badhiya", "mast", "zabardast", "thanks bhai",
        "thank you yaar", "bohot acha", "sahi hai", "badiya", "good work",
        "धन्यवाद", "शुक्रिया", "बहुत बढ़िया", "शानदार",
    ],
    "GOODBYE": [
        "bye", "goodbye", "good bye", "ok bye", "see you", "see ya", "take care",
        "alvida", "chalo bye", "milte hai", "milte hain", "baad me milte hai", "ok done bye",
        "चलो बाय", "अलविदा", "फिर मिलते हैं", "ठीक है बाय",
    ],
    "URGENT_WAITLIST_HELP": [
        "sab waiting aa raha hai kya karu", "all trains waitlisted what to do",
        "koi bhi confirm nhi hai urgent hai", "bahut urgent hai confirm seat chahiye",
        "no confirmed seat available how to get ticket", "waiting hai confirm kaise milega",
        "urgent travel hai seat nahi mil rahi", "sab wl hai koi jugaad batao",
        "direct train me seat nhi hai kya karu", "how to get confirmed ticket urgently",
        "कोई भी सीट कन्फर्म नहीं है क्या करूँ", "बहुत अर्जेंट है टिकट चाहिए",
    ],
    "BOOK_COMMAND": [
        "book", "booking", "book karo", "book krdo", "book kardo", "book kar de",
        "buk krdo", "buking karo", "tkt book karo", "ticket book karo", "ticket kat do",
        "ticket kaat do", "ticket banao", "seat book karni hai", "seat reserve karo",
        "booking form kholo", "open booking form", "form kholo", "booking shuru karo",
        "ye wala book krdo", "yeh wala book kardo", "ye wali train book karo",
        "first train book krdo", "book first train", "book 1st train", "pehli train book karo",
        "pehla wala book karo", "1st wali 3a me book karo", "option 1 book karo",
        "second train book krdo", "book 2nd train", "dusri train book karo",
        "dusri wali 3a me book karo", "2nd train tatkal book krdo", "option 2 book karo",
        "third train book karo", "book 3rd train", "teesri train book krdo",
        "best train book krdo", "book best option", "book this one", "book this train",
        "iski booking krdo", "sabse sasta book krdo", "cheapest train book karo",
        "fastest train book krdo", "12952 book krdo", "12952 3a book karo",
        "book train 12958", "15014 sleeper book krdo", "12461 2a book kar do",
        "ranikhet book krdo", "mandore express book karo", "rajdhani 3a book krdo",
        "confirm krdo ye wala", "confrim krdo", "review open karo", "irctc par le jao",
        "proceed to booking", "ticket bana do first wali ka", "pnr 1 book krdo", "pnr 2 book karo",
        "पहली ट्रेन बुक कर दो", "ये वाला बुक कर दो", "दूसरी ट्रेन बुक करो",
        "टिकट काट दो", "टिकट बुक करो", "बुकिंग फॉर्म खोलो", "सीट बुक करनी है",
    ],
    "FORM_EDIT_HELP": [
        "form edit karo", "edit kro form", "form edit karna hai", "edit form",
        "passenger details edit karo", "passenger details badalni hai", "passenger change karna hai",
        "naam galat hai thik karo", "naam badal do", "name change karna hai",
        "age galat hai", "age change karni hai", "gender change karna hai",
        "berth change karni hai", "lower berth chahiye form me", "mobile number update karo",
        "phone nambar change karo", "ek aur passenger add karo", "passenger jodo",
        "dusra passenger hata do", "remove passenger", "pasenger edit kro",
        "फॉर्म एडिट करो", "नाम बदल दो", "पैसेंजर डिटेल्स बदलनी है", "उम्र बदल दो",
    ],
    "RESULT_QA": [
        "sabse fast train kaunsi hai", "which train is fastest", "fastest train konsi hai",
        "sabse kam time kisme lagega", "shortest duration train",
        "sabse sasta ticket kaunsa hai", "cheapest train konsi hai", "lowest fare train",
        "sabse kam kiraya kiska hai", "which is cheapest",
        "confirm hone ka sabse zyada chance kisme hai", "highest confirmation chance",
        "kaunsi wl confirm hogi", "best chance train konsi hai",
        "split me koi confirm hai kya", "any confirmed split option",
        "subah ki koi train hai", "raat ki train kaunsi hai", "best train konsi hai inme se",
        "सबसे तेज़ ट्रेन कौन सी है", "सबसे सस्ता टिकट कौन सा है",
    ],
    "FAQ_TATKAL": [
        "tatkal kitne baje khulta hai", "tatkal booking timing", "what time does tatkal open",
        "tatkal rules", "premium tatkal kya hota hai", "tatkal ac timing", "tatkal sleeper timing",
        "agent tatkal timing", "agent ke liye tatkal kab khulta hai", "agent tatkal time 10 30",
        "can agent book premium tatkal", "agent tatkal booking rules", "b2b agent tatkal time",
        "tatkal me kitne passengers book kar sakte hai", "tatkal ticket refund rules",
        "tatkal kab book kar sakte hai", "tatkal opening time",
        "तत्काल कितने बजे खुलता है", "एजेंट तत्काल टाइमिंग क्या है", "तत्काल के नियम क्या हैं",
    ],
    "FAQ_WL_QUOTA": [
        "gnwl rlwl pqwl difference", "gnwl vs pqwl", "rlwl kya hota hai", "pqwl confirm hota hai kya",
        "rac kya hota hai", "rac vs wl", "tqwl confirm chance", "kaunsa wl jaldi confirm hota hai",
        "what is gnwl and rlwl", "difference between gnwl rlwl pqwl", "waitlist types explained",
        "GNWL और RLWL में क्या फर्क है", "RAC क्या होता है",
    ],
    "FAQ_CANCELLATION": [
        "ticket cancel karu to kitna refund milega", "cancellation charges irctc",
        "irctc refund rules", "confirm ticket cancel charge", "wl ticket cancel refund",
        "chart ke baad ticket cancel", "tdr refund rules", "kitna paisa katega cancel karne par",
        "how much cancellation fee in sleeper 3a", "auto refund for waiting ticket",
        "टिकट कैंसिल करने पर कितना चार्ज कटता है", "रिफंड नियम क्या हैं",
    ],
    "FAQ_CHARTING": [
        "chart kab banta hai", "charting time rule", "first chart kab prepare hota hai",
        "second chart timing", "current booking kab khulti hai", "curr avbl kya hota hai",
        "when is railway chart prepared", "chart preparation timing irctc",
        "चार्ट कितने घंटे पहले बनता है", "करंट बुकिंग कब खुलती है",
    ],
    "FAQ_ARP_RULES": [
        "arp kitne din ka hota hai", "kitne din pehle ticket book kar sakte hai",
        "advance reservation period irctc", "how many days before can i book train",
        "opening day agent booking time", "agent arp timing 8 30", "8 30 am agent rule",
        "ek pnr me kitne passenger book ho sakte", "max passengers per ticket",
        "child ticket age limit rules", "senior citizen lower berth quota rules",
        "boarding point kaise change kare", "boarding station change limit",
        "कितने दिन पहले टिकट बुक कर सकते हैं", "एक टिकट में कितने लोग जा सकते हैं",
    ],
    "FAQ_SPLIT_2PNR": [
        "split journey kya hota hai", "2 pnr booking kaise kaam karta hai",
        "same train split kya hai", "same train me seat kaise change hoti hai",
        "how does split journey work", "what is train jugaad split ticket",
        "break journey 2 pnr explain", "split ticket safe hai kya",
        "स्प्लिट जर्नी क्या होता है", "2 PNR टिकट कैसे काम करता है",
    ],
    "ADVISORY_COMPARE_TRAINS": [
        "compare top 2 trains", "compare these two trains", "which train is better",
        "12952 aur 12954 me se kaunsi better hai", "in dono trains me se kaunsi achi hai",
        "dono me se kaunsi train better hai", "12952 vs 12954", "22482 vs 12461",
        "top 2 trains compare karo", "inme se kaunsi train best hai compare karo",
        "rajdhani aur duronto me kaunsi better hai", "dono trains compare karke batao",
        "दोनों ट्रेन में से कौनसी अच्छी है", "टॉप 2 ट्रेन कम्पेयर करो",
    ],
    "ADVISORY_RAC_WL_VS_SPLIT": [
        "rac lu ya split", "rac le lu ya 2 pnr split book karun", "wl lu ya split book karu",
        "waiting ticket lu ya split ticket", "should i book rac or split",
        "should i wait for wl or book split", "kya rac safe hai ya split book karun",
        "direct wl lu ya tatkal try karun", "wl confirm hoga ya split lena better hai",
        "rac 20 safe hai kya ya split lu", "waiting 30 lu ya 2 pnr split",
        "आरएसी लूँ या स्प्लिट बुक करूँ", "वेटिंग लूँ या स्प्लिट टिकट",
    ],
    "ADVISORY_CLASS_COMFORT": [
        "3e vs 3a", "3e aur 3a me kya farak hai", "difference between 3e and 3a",
        "3e lu ya 3a", "sl lu ya 3a", "3a lu ya 2a", "kaunsi class best rahegi",
        "which class is better 3e or 3a", "3ac economy kaisa hota hai",
        "berth preference kya daalu", "which berth is best for senior citizen",
        "side lower lu ya lower berth", "lower berth kaise milega",
        "3E और 3A में क्या फर्क है", "बर्थ कौनसी चुनूँ",
    ],
    "ADVISORY_FAMILY_SENIOR_BEST": [
        "family ke liye kaunsi train best hai", "senior citizen ke liye kaunsi train achi hai",
        "mummy papa ke liye kaunsi train lu", "parents ke sath kaunsi train best rahegi",
        "best train for family and kids", "best train for elderly parents",
        "comfortable timing wali train batao", "subah ya shaam ki comfortable train batao",
        "raat me arrival na ho aisi train batao", "baccho ke sath kaunsi train safe rahegi",
        "परिवार के लिए कौनसी ट्रेन बेस्ट है", "सीनियर सिटीजन के लिए कौनसी ट्रेन अच्छी है",
    ],
    "ADVISORY_WL_TYPES_QUOTA": [
        "gnwl vs pqwl", "gnwl pqwl rlwl me kya farak hai", "difference between gnwl and pqwl",
        "kaunsa wl sabse jaldi confirm hota hai", "which waitlist confirms fastest",
        "pqwl confirm hota hai kya", "rlwl kya hota hai", "tqwl confirm hota hai kya",
        "rac kya hota hai", "rac me seat milti hai kya", "pqwl aur rlwl me difference",
        "GNWL और PQWL में क्या फर्क है", "कौनसी वेटिंग जल्दी कन्फर्म होती है",
    ],
    "ADVISORY_STATION_GUIDE": [
        "goa me kaunsa station best hai", "north goa ke liye kaunsa station paas hai",
        "thvm ya mao kaunsa station lu", "madgaon vs thivim", "karmali vs madgaon",
        "delhi me ndls dli nzm me kya farak hai", "delhi stations guide",
        "mumbai me csmt mmct ltt me kaunsa paas hai", "mumbai stations guide",
        "bangalore me sbc ypr smvb kaunsa station best hai", "which station in goa is nearest to baga",
        "गोवा में कौनसा स्टेशन सबसे पास है", "दिल्ली में कौनसा स्टेशन अच्छा है",
    ],
    "ADVISORY_RECOMMEND_BEST": [
        "tum batao kaunsi train lu", "tum batao kya book karun", "best option suggest karo",
        "confused hu kaunsi train lu", "i am confused which train should i book",
        "meri jagah hote to kaunsi train lete", "what would you recommend",
        "apna best decision batao", "recommend best train", "kaunsi train book karni chahiye",
        "sabse sahi option konsa rahega", "please decide for me which train",
        "तुम बताओ कौनसी ट्रेन लूँ", "मुझे समझ नहीं आ रहा कौनसी बुक करूँ",
    ],
    "TRAIN_SEARCH": [
        "delhi se mumbai kal 3a", "delhi to jodhpur tomorrow sleeper",
        "jaipur se ahmedabad parso", "ndls to mmct 25 dec 2a",
        "delhi se jodhpur ranikhet express", "mumbai se pune morning train",
        "kolkata to delhi rajdhani", "patna se delhi kal only confirmed",
        "lucknow to delhi tatkal 3a", "bangalore to chennai shatabdi",
        "agla din check karo", "next day trains", "tatkal me dekho",
        "split", "split dikhao", "split check karo", "2 pnr dikhao", "split options", "show split trains",
        "return trip", "wapsi ki train dikhao", "sirf sleeper dikhao",
        "only confirmed dikhao", "sabhi trains dikhao", "show all trains",
        "from dli", "from nzm", "switch to anvt", "12952", "15014",
        "दिल्ली से जोधपुर कल स्लीपर", "मुंबई से दिल्ली 3A", "पुणे ते मुंबई उद्या",
        "pune to goa 15 feb", "chennai to hyderabad tonight", "bhopal to indore",
    ],
    "OFF_TOPIC_UNKNOWN": [
        "aaj mausam kaisa hai", "what is the weather today",
        "cricket score kya hai", "ipl match winner",
        "write python code for sorting", "solve 2 + 2", "who is pm of india",
        "asdfghjkl", "xyz123", "blah blah", "random text here",
        "kuch bhi", "test", "testing 123", "abc", "hello world program",
        "pizza order kar do", "flight ticket chahiye", "hotel book karo",
        "आज मौसम कैसा है", "क्रिकेट स्कोर बताओ",
    ],
}


def build_training_dataset(seed: int = 42) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    texts: list[str] = []
    labels: list[str] = []

    prefixes = ["", "please ", "pls ", "bhai ", "yaar ", "sir ", "hey ", "hello ", "sun ", "acha ", "ek baat batao "]
    suffixes = ["", "?", "!", " please", " bhai", " yaar", " batao", " pls", " ji", " na"]

    for intent, seeds in INTENT_SEEDS.items():
        for s in seeds:
            texts.append(s.lower().strip())
            labels.append(intent)
            # Generate richer natural variations so classifier generalizes sharply across phrasing & typos
            for _ in range(12):
                p = rng.choice(prefixes)
                sf = rng.choice(suffixes)
                if intent in {"GREETING", "THANKS", "GOODBYE", "AGREE_CONTINUE", "DISAGREE_NO"} and rng.random() < 0.65:
                    p = ""
                if intent == "TRAIN_SEARCH":
                    p = ""
                    sf = ""
                variant = f"{p}{s}{sf}".strip().lower()
                # Occasional light typo simulation on ASCII words
                if rng.random() < 0.20 and variant.isascii() and len(variant) > 6:
                    pos = rng.randint(2, len(variant) - 2)
                    if variant[pos].isalpha():
                        variant = variant[:pos] + variant[pos + 1 :]
                texts.append(variant)
                labels.append(intent)

    # Extra synthetic TRAIN_SEARCH combinations so real routes NEVER misclassify as small-talk
    cities = [
        "delhi", "mumbai", "jodhpur", "jaipur", "pune", "ahmedabad", "kolkata",
        "chennai", "bangalore", "hyderabad", "lucknow", "patna", "bhopal",
        "varanasi", "kanpur", "surat", "nagpur", "indore", "kota", "ajmer",
        "ndls", "dli", "mmct", "csmt", "ju", "jp", "adi", "hwh", "sbc", "pnbe",
    ]
    dates = ["", " kal", " parso", " today", " tomorrow", " 20 dec", " 12 feb", " 15 jan"]
    classes = ["", " sl", " 3a", " 2a", " 1a", " cc", " sleeper", " 3a sl"]
    connectors = [" se ", " to ", " -> "]
    for _ in range(420):
        c1, c2 = rng.sample(cities, 2)
        conn = rng.choice(connectors)
        d = rng.choice(dates)
        cl = rng.choice(classes)
        extra = rng.choice(["", " confirmed", " split", " tatkal", " train", " only available"])
        texts.append(f"{c1}{conn}{c2}{d}{cl}{extra}".strip())
        labels.append("TRAIN_SEARCH")

    return texts, labels


def _audit_zero_sklearn(obj: object, path: str = "root", seen: set[int] | None = None) -> list[str]:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return []
    seen.add(oid)
    bad: list[str] = []
    mod = type(obj).__module__
    if mod.startswith("sklearn"):
        bad.append(f"{path}: {mod}.{type(obj).__name__}")
        return bad
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_audit_zero_sklearn(v, f"{path}[{k!r}]", seen))
    elif isinstance(obj, (list, tuple, set)):
        for i, v in enumerate(obj):
            bad.extend(_audit_zero_sklearn(v, f"{path}[{i}]", seen))
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            bad.extend(_audit_zero_sklearn(v, f"{path}.{k}", seen))
    return bad


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "conversation_model.joblib",
    )
    args = parser.parse_args()

    texts, labels = build_training_dataset(seed=42)
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.18, random_state=42, stratify=labels
    )

    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=4500,
        sublinear_tf=True,
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=6500,
        sublinear_tf=True,
        lowercase=True,
    )
    union = FeatureUnion([("word", word_vec), ("char", char_vec)])
    X_tr = union.fit_transform(X_train)
    X_va = union.transform(X_val)

    clf = LogisticRegression(
        C=4.0,
        max_iter=300,
        solver="lbfgs",
    )
    clf.fit(X_tr, y_train)
    preds = clf.predict(X_va)
    acc = float(accuracy_score(y_val, preds))
    macro_f1 = float(f1_score(y_val, preds, average="macro"))

    # Refit on 100% data for production model
    X_all = union.fit_transform(texts)
    clf.fit(X_all, labels)

    model = RailConversationModel()
    model.vectorizer_ = PortableWordCharVectorizer.from_sklearn_feature_union(union)
    model.intent_clf_ = PortableLinearClassifier.from_sklearn(clf)
    now_iso = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model.model_version = f"conv-{now_iso}"
    model.trained_at = datetime.now(timezone.utc).isoformat()
    model.metrics = {
        "train_samples": len(texts),
        "num_intents": len(INTENT_SEEDS),
        "val_accuracy": round(acc, 4),
        "val_macro_f1": round(macro_f1, 4),
    }

    bad = _audit_zero_sklearn(model)
    if bad:
        raise RuntimeError(f"Non-portable sklearn objects found: {bad[:5]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output, compress=3)
    size_kb = args.output.stat().st_size / 1024.0
    print(
        f"Saved {args.output} ({size_kb:.1f} KB) | version={model.model_version} | "
        f"val_acc={acc:.4f} | val_macro_f1={macro_f1:.4f} | sklearn_objs=0"
    )


if __name__ == "__main__":
    main()
