"""
Generator for pronunciation_lexicon.json + transliteration_map.json across every
language Indic Parler-TTS has a voice for (speakers.json): as bn brx doi gu hi kn
ml mni mr ne or pa sa ta te (+ en handled separately).

Approach (consistent + regenerable):
  - Per-SCRIPT tables: letters A-Z, abugida rules (consonants / digraphs / vowel
    signs / independent vowels / virama).  Multiple languages share one script
    (e.g. hi/mr/sa/ne/brx/doi -> Devanagari; bn/as -> Bengali).
  - One PHONETIC spelling per loanword / word-acronym, rendered into each script
    by the same abugida algorithm the runtime uses -> curated `words` and
    word-acronym `text` in every language.
  - Letter-type acronyms are derived by joining the script's letter names.
  - Tamil's audited `words` are kept verbatim (not regenerated).
Vowel keys: a aa i ee u oo e ae o oh ai au   (ae = "cat" vowel, ee = long-i,
oo = long-u, e/ae = short/long-e, o/oh = short/long-o). Consonant keys are
lowercase (runtime lowercases input); English t/d render RETROFLEX as Indians
pronounce English loanwords.
"""
import json
from pathlib import Path

REPO = Path("/home/arul/projects/voice-assistant")

# --------------------------------------------------------------------------
# language -> script family
# --------------------------------------------------------------------------
LANG_SCRIPT = {
    "hi": "deva", "mr": "deva", "sa": "deva", "ne": "deva", "brx": "deva", "doi": "deva",
    "bn": "beng", "as": "beng", "mni": "beng",   # Manipuri: Bengali-script fallback
    "gu": "gujr", "pa": "guru", "or": "orya",
    "ta": "taml", "te": "telu", "kn": "knda", "ml": "mlym",
}
ALL_LANGS = list(LANG_SCRIPT)

# --------------------------------------------------------------------------
# Per-script LETTER NAMES (A-Z)
# --------------------------------------------------------------------------
LETTERS = {
"deva": {"A":"ए","B":"बी","C":"सी","D":"डी","E":"ई","F":"एफ़","G":"जी","H":"एच","I":"आई","J":"जे","K":"के","L":"एल","M":"एम","N":"एन","O":"ओ","P":"पी","Q":"क्यू","R":"आर","S":"एस","T":"टी","U":"यू","V":"वी","W":"डब्ल्यू","X":"एक्स","Y":"वाई","Z":"ज़ेड"},
"beng": {"A":"এ","B":"বি","C":"সি","D":"ডি","E":"ই","F":"এফ","G":"জি","H":"এইচ","I":"আই","J":"জে","K":"কে","L":"এল","M":"এম","N":"এন","O":"ও","P":"পি","Q":"কিউ","R":"আর","S":"এস","T":"টি","U":"ইউ","V":"ভি","W":"ডব্লিউ","X":"এক্স","Y":"ওয়াই","Z":"জেড"},
"gujr": {"A":"એ","B":"બી","C":"સી","D":"ડી","E":"ઈ","F":"એફ","G":"જી","H":"એચ","I":"આઈ","J":"જે","K":"કે","L":"એલ","M":"એમ","N":"એન","O":"ઓ","P":"પી","Q":"ક્યૂ","R":"આર","S":"એસ","T":"ટી","U":"યુ","V":"વી","W":"ડબલ્યુ","X":"એક્સ","Y":"વાય","Z":"ઝેડ"},
"guru": {"A":"ਏ","B":"ਬੀ","C":"ਸੀ","D":"ਡੀ","E":"ਈ","F":"ਐਫ਼","G":"ਜੀ","H":"ਏਚ","I":"ਆਈ","J":"ਜੇ","K":"ਕੇ","L":"ਐਲ","M":"ਐਮ","N":"ਐਨ","O":"ਓ","P":"ਪੀ","Q":"ਕਿਊ","R":"ਆਰ","S":"ਐਸ","T":"ਟੀ","U":"ਯੂ","V":"ਵੀ","W":"ਡਬਲਯੂ","X":"ਐਕਸ","Y":"ਵਾਈ","Z":"ਜ਼ੈੱਡ"},
"orya": {"A":"ଏ","B":"ବି","C":"ସି","D":"ଡି","E":"ଇ","F":"ଏଫ୍","G":"ଜି","H":"ଏଚ୍","I":"ଆଇ","J":"ଜେ","K":"କେ","L":"ଏଲ୍","M":"ଏମ୍","N":"ଏନ୍","O":"ଓ","P":"ପି","Q":"କ୍ୟୁ","R":"ଆର୍","S":"ଏସ୍","T":"ଟି","U":"ୟୁ","V":"ଭି","W":"ଡବ୍ଲ୍ୟୁ","X":"ଏକ୍ସ","Y":"ୱାଇ","Z":"ଜେଡ୍"},
"taml": {"A":"ஏ","B":"பி","C":"சி","D":"டி","E":"இ","F":"எஃப்","G":"ஜி","H":"ஏச்","I":"ஐ","J":"ஜே","K":"கே","L":"எல்","M":"எம்","N":"என்","O":"ஓ","P":"பி","Q":"க்யூ","R":"ஆர்","S":"எஸ்","T":"டி","U":"யூ","V":"வி","W":"டபிள்யூ","X":"எக்ஸ்","Y":"வை","Z":"செட்"},
"telu": {"A":"ఏ","B":"బి","C":"సి","D":"డి","E":"ఇ","F":"ఎఫ్","G":"జి","H":"హెచ్","I":"ఐ","J":"జే","K":"కే","L":"ఎల్","M":"ఎం","N":"ఎన్","O":"ఓ","P":"పి","Q":"క్యూ","R":"ఆర్","S":"ఎస్","T":"టి","U":"యు","V":"వి","W":"డబ్ల్యూ","X":"ఎక్స్","Y":"వై","Z":"జెడ్"},
"knda": {"A":"ಎ","B":"ಬಿ","C":"ಸಿ","D":"ಡಿ","E":"ಇ","F":"ಎಫ್","G":"ಜಿ","H":"ಹೆಚ್","I":"ಐ","J":"ಜೆ","K":"ಕೆ","L":"ಎಲ್","M":"ಎಂ","N":"ಎನ್","O":"ಓ","P":"ಪಿ","Q":"ಕ್ಯೂ","R":"ಆರ್","S":"ಎಸ್","T":"ಟಿ","U":"ಯು","V":"ವಿ","W":"ಡಬ್ಲ್ಯೂ","X":"ಎಕ್ಸ್","Y":"ವೈ","Z":"ಜೆಡ್"},
"mlym": {"A":"ഏ","B":"ബി","C":"സി","D":"ഡി","E":"ഇ","F":"എഫ്","G":"ജി","H":"എച്ച്","I":"ഐ","J":"ജെ","K":"കെ","L":"എൽ","M":"എം","N":"എൻ","O":"ഓ","P":"പി","Q":"ക്യൂ","R":"ആർ","S":"എസ്","T":"ടി","U":"യു","V":"വി","W":"ഡബ്ല്യു","X":"എക്സ്","Y":"വൈ","Z":"സെഡ്"},
}

# --------------------------------------------------------------------------
# Per-script ABUGIDA rules.  cons/digraphs -> PURE consonant (with virama).
# --------------------------------------------------------------------------
V = "्"  # will be overridden per script below via the `virama` field
def deva():
    vir="्"
    return {
      "virama":vir,
      "digraph_consonants":{"kh":"ख"+vir,"gh":"घ"+vir,"ch":"च"+vir,"chh":"छ"+vir,"jh":"झ"+vir,"ph":"फ"+vir,"th":"थ"+vir,"dh":"ध"+vir,"sh":"श"+vir,"ng":"ङ"+vir,"ny":"ञ"+vir},
      "consonants":{"k":"क"+vir,"g":"ग"+vir,"c":"क"+vir,"j":"ज"+vir,"t":"ट"+vir,"d":"ड"+vir,"n":"न"+vir,"p":"प"+vir,"f":"फ़"+vir,"b":"ब"+vir,"m":"म"+vir,"y":"य"+vir,"r":"र"+vir,"l":"ल"+vir,"v":"व"+vir,"w":"व"+vir,"s":"स"+vir,"h":"ह"+vir,"z":"ज़"+vir,"x":"क्स"+vir},
      "vowel_signs":{"aa":"ा","ee":"ी","oo":"ू","ai":"ै","au":"ौ","ae":"ॅ","a":"","e":"े","i":"ि","o":"ो","oh":"ो","u":"ु"},
      "independent_vowels":{"aa":"आ","ee":"ई","oo":"ऊ","ai":"ऐ","au":"औ","ae":"ऍ","a":"अ","e":"ए","i":"इ","o":"ओ","oh":"ओ","u":"उ"},
    }
def beng():
    vir="্"
    return {
      "virama":vir,
      "digraph_consonants":{"kh":"খ"+vir,"gh":"ঘ"+vir,"ch":"চ"+vir,"chh":"ছ"+vir,"jh":"ঝ"+vir,"ph":"ফ"+vir,"th":"থ"+vir,"dh":"ধ"+vir,"sh":"শ"+vir,"ng":"ঙ"+vir,"ny":"ঞ"+vir},
      "consonants":{"k":"ক"+vir,"g":"গ"+vir,"c":"ক"+vir,"j":"জ"+vir,"t":"ট"+vir,"d":"ড"+vir,"n":"ন"+vir,"p":"প"+vir,"f":"ফ"+vir,"b":"ব"+vir,"m":"ম"+vir,"y":"য়"+vir,"r":"র"+vir,"l":"ল"+vir,"v":"ভ"+vir,"w":"ও"+vir,"s":"স"+vir,"h":"হ"+vir,"z":"জ"+vir,"x":"ক্স"+vir},
      "vowel_signs":{"aa":"া","ee":"ী","oo":"ূ","ai":"ৈ","au":"ৌ","ae":"্যা","a":"","e":"ে","i":"ি","o":"ো","oh":"ো","u":"ু"},
      "independent_vowels":{"aa":"আ","ee":"ঈ","oo":"ঊ","ai":"ঐ","au":"ঔ","ae":"অ্যা","a":"অ","e":"এ","i":"ই","o":"ও","oh":"ও","u":"উ"},
    }
def gujr():
    vir="્"
    return {
      "virama":vir,
      "digraph_consonants":{"kh":"ખ"+vir,"gh":"ઘ"+vir,"ch":"ચ"+vir,"chh":"છ"+vir,"jh":"ઝ"+vir,"ph":"ફ"+vir,"th":"થ"+vir,"dh":"ધ"+vir,"sh":"શ"+vir,"ng":"ઙ"+vir,"ny":"ઞ"+vir},
      "consonants":{"k":"ક"+vir,"g":"ગ"+vir,"c":"ક"+vir,"j":"જ"+vir,"t":"ટ"+vir,"d":"ડ"+vir,"n":"ન"+vir,"p":"પ"+vir,"f":"ફ"+vir,"b":"બ"+vir,"m":"મ"+vir,"y":"ય"+vir,"r":"ર"+vir,"l":"લ"+vir,"v":"વ"+vir,"w":"વ"+vir,"s":"સ"+vir,"h":"હ"+vir,"z":"ઝ"+vir,"x":"ક્સ"+vir},
      "vowel_signs":{"aa":"ા","ee":"ી","oo":"ૂ","ai":"ૈ","au":"ૌ","ae":"ૅ","a":"","e":"ે","i":"િ","o":"ો","oh":"ો","u":"ુ"},
      "independent_vowels":{"aa":"આ","ee":"ઈ","oo":"ઊ","ai":"ઐ","au":"ઔ","ae":"ઍ","a":"અ","e":"એ","i":"ઇ","o":"ઓ","oh":"ઓ","u":"ઉ"},
    }
def guru():
    vir="੍"
    return {
      "virama":vir,
      "digraph_consonants":{"kh":"ਖ"+vir,"gh":"ਘ"+vir,"ch":"ਚ"+vir,"chh":"ਛ"+vir,"jh":"ਝ"+vir,"ph":"ਫ"+vir,"th":"ਥ"+vir,"dh":"ਧ"+vir,"sh":"ਸ਼"+vir,"ng":"ਙ"+vir,"ny":"ਞ"+vir},
      "consonants":{"k":"ਕ"+vir,"g":"ਗ"+vir,"c":"ਕ"+vir,"j":"ਜ"+vir,"t":"ਟ"+vir,"d":"ਡ"+vir,"n":"ਨ"+vir,"p":"ਪ"+vir,"f":"ਫ਼"+vir,"b":"ਬ"+vir,"m":"ਮ"+vir,"y":"ਯ"+vir,"r":"ਰ"+vir,"l":"ਲ"+vir,"v":"ਵ"+vir,"w":"ਵ"+vir,"s":"ਸ"+vir,"h":"ਹ"+vir,"z":"ਜ਼"+vir,"x":"ਕਸ"+vir},
      "vowel_signs":{"aa":"ਾ","ee":"ੀ","oo":"ੂ","ai":"ੈ","au":"ੌ","ae":"ੈ","a":"","e":"ੇ","i":"ਿ","o":"ੋ","oh":"ੋ","u":"ੁ"},
      "independent_vowels":{"aa":"ਆ","ee":"ਈ","oo":"ਊ","ai":"ਐ","au":"ਔ","ae":"ਐ","a":"ਅ","e":"ਏ","i":"ਇ","o":"ਓ","oh":"ਓ","u":"ਉ"},
    }
def orya():
    vir="୍"
    return {
      "virama":vir,
      "digraph_consonants":{"kh":"ଖ"+vir,"gh":"ଘ"+vir,"ch":"ଚ"+vir,"chh":"ଛ"+vir,"jh":"ଝ"+vir,"ph":"ଫ"+vir,"th":"ଥ"+vir,"dh":"ଧ"+vir,"sh":"ଶ"+vir,"ng":"ଙ"+vir,"ny":"ଞ"+vir},
      "consonants":{"k":"କ"+vir,"g":"ଗ"+vir,"c":"କ"+vir,"j":"ଜ"+vir,"t":"ଟ"+vir,"d":"ଡ"+vir,"n":"ନ"+vir,"p":"ପ"+vir,"f":"ଫ"+vir,"b":"ବ"+vir,"m":"ମ"+vir,"y":"ୟ"+vir,"r":"ର"+vir,"l":"ଲ"+vir,"v":"ଭ"+vir,"w":"ଓ"+vir,"s":"ସ"+vir,"h":"ହ"+vir,"z":"ଜ"+vir,"x":"କ୍ସ"+vir},
      "vowel_signs":{"aa":"ା","ee":"ୀ","oo":"ୂ","ai":"ୈ","au":"ୌ","ae":"ାଏ","a":"","e":"େ","i":"ି","o":"ୋ","oh":"ୋ","u":"ୁ"},
      "independent_vowels":{"aa":"ଆ","ee":"ଈ","oo":"ଊ","ai":"ଐ","au":"ଔ","ae":"ଏ","a":"ଅ","e":"ଏ","i":"ଇ","o":"ଓ","oh":"ଓ","u":"ଉ"},
    }
def taml():
    vir="்"
    return {
      "virama":vir,
      "digraph_consonants":{"sh":"ஷ"+vir,"ch":"ச"+vir,"th":"த"+vir,"ph":"ஃப"+vir,"kh":"க"+vir,"gh":"க"+vir,"ng":"ங"+vir,"ny":"ஞ"+vir,"ck":"க"+vir},
      "consonants":{"b":"ப"+vir,"c":"க"+vir,"d":"ட"+vir,"f":"ஃப"+vir,"g":"க"+vir,"h":"ஹ"+vir,"j":"ஜ"+vir,"k":"க"+vir,"l":"ல"+vir,"m":"ம"+vir,"n":"ன"+vir,"p":"ப"+vir,"q":"க"+vir,"r":"ர"+vir,"s":"ஸ"+vir,"t":"ட"+vir,"v":"வ"+vir,"w":"வ"+vir,"x":"க்ஸ"+vir,"y":"ய"+vir,"z":"ஸ"+vir},
      "vowel_signs":{"aa":"ா","ee":"ீ","oo":"ூ","ai":"ை","au":"ௌ","ae":"ே","a":"","e":"ெ","i":"ி","o":"ொ","oh":"ோ","u":"ு"},
      "independent_vowels":{"aa":"ஆ","ee":"ஈ","oo":"ஊ","ai":"ஐ","au":"ஔ","ae":"ஏ","a":"அ","e":"எ","i":"இ","o":"ஒ","oh":"ஓ","u":"உ"},
    }
def telu():
    vir="్"
    return {
      "virama":vir,
      "digraph_consonants":{"kh":"ఖ"+vir,"gh":"ఘ"+vir,"ch":"చ"+vir,"chh":"ఛ"+vir,"jh":"ఝ"+vir,"ph":"ఫ"+vir,"th":"థ"+vir,"dh":"ధ"+vir,"sh":"ష"+vir,"ng":"ఙ"+vir,"ny":"ఞ"+vir},
      "consonants":{"k":"క"+vir,"g":"గ"+vir,"c":"క"+vir,"j":"జ"+vir,"t":"ట"+vir,"d":"డ"+vir,"n":"న"+vir,"p":"ప"+vir,"f":"ఫ"+vir,"b":"బ"+vir,"m":"మ"+vir,"y":"య"+vir,"r":"ర"+vir,"l":"ల"+vir,"v":"వ"+vir,"w":"వ"+vir,"s":"స"+vir,"h":"హ"+vir,"z":"జ"+vir,"x":"క్స"+vir},
      "vowel_signs":{"aa":"ా","ee":"ీ","oo":"ూ","ai":"ై","au":"ౌ","ae":"ే","a":"","e":"ె","i":"ి","o":"ొ","oh":"ో","u":"ు"},
      "independent_vowels":{"aa":"ఆ","ee":"ఈ","oo":"ఊ","ai":"ఐ","au":"ఔ","ae":"ఏ","a":"అ","e":"ఎ","i":"ఇ","o":"ఒ","oh":"ఓ","u":"ఉ"},
    }
def knda():
    vir="್"
    return {
      "virama":vir,
      "digraph_consonants":{"kh":"ಖ"+vir,"gh":"ಘ"+vir,"ch":"ಚ"+vir,"chh":"ಛ"+vir,"jh":"ಝ"+vir,"ph":"ಫ"+vir,"th":"ಥ"+vir,"dh":"ಧ"+vir,"sh":"ಷ"+vir,"ng":"ಙ"+vir,"ny":"ಞ"+vir},
      "consonants":{"k":"ಕ"+vir,"g":"ಗ"+vir,"c":"ಕ"+vir,"j":"ಜ"+vir,"t":"ಟ"+vir,"d":"ಡ"+vir,"n":"ನ"+vir,"p":"ಪ"+vir,"f":"ಫ"+vir,"b":"ಬ"+vir,"m":"ಮ"+vir,"y":"ಯ"+vir,"r":"ರ"+vir,"l":"ಲ"+vir,"v":"ವ"+vir,"w":"ವ"+vir,"s":"ಸ"+vir,"h":"ಹ"+vir,"z":"ಜ"+vir,"x":"ಕ್ಸ"+vir},
      "vowel_signs":{"aa":"ಾ","ee":"ೀ","oo":"ೂ","ai":"ೈ","au":"ೌ","ae":"ೇ","a":"","e":"ೆ","i":"ಿ","o":"ೊ","oh":"ೋ","u":"ು"},
      "independent_vowels":{"aa":"ಆ","ee":"ಈ","oo":"ಊ","ai":"ಐ","au":"ಔ","ae":"ಏ","a":"ಅ","e":"ಎ","i":"ಇ","o":"ಒ","oh":"ಓ","u":"ಉ"},
    }
def mlym():
    vir="്"
    return {
      "virama":vir,
      "digraph_consonants":{"kh":"ഖ"+vir,"gh":"ഘ"+vir,"ch":"ച"+vir,"chh":"ഛ"+vir,"jh":"ഝ"+vir,"ph":"ഫ"+vir,"th":"ഥ"+vir,"dh":"ധ"+vir,"sh":"ഷ"+vir,"ng":"ങ"+vir,"ny":"ഞ"+vir},
      "consonants":{"k":"ക"+vir,"g":"ഗ"+vir,"c":"ക"+vir,"j":"ജ"+vir,"t":"ട"+vir,"d":"ഡ"+vir,"n":"ന"+vir,"p":"പ"+vir,"f":"ഫ"+vir,"b":"ബ"+vir,"m":"മ"+vir,"y":"യ"+vir,"r":"ര"+vir,"l":"ല"+vir,"v":"വ"+vir,"w":"വ"+vir,"s":"സ"+vir,"h":"ഹ"+vir,"z":"സ"+vir,"x":"ക്സ"+vir},
      "vowel_signs":{"aa":"ാ","ee":"ീ","oo":"ൂ","ai":"ൈ","au":"ൌ","ae":"േ","a":"","e":"െ","i":"ി","o":"ൊ","oh":"ോ","u":"ു"},
      "independent_vowels":{"aa":"ആ","ee":"ഈ","oo":"ഊ","ai":"ഐ","au":"ഔ","ae":"ഏ","a":"അ","e":"എ","i":"ഇ","o":"ഒ","oh":"ഓ","u":"ഉ"},
    }
ABUGIDA = {"deva":deva(),"beng":beng(),"gujr":gujr(),"guru":guru(),"orya":orya(),
           "taml":taml(),"telu":telu(),"knda":knda(),"mlym":mlym()}

# --------------------------------------------------------------------------
# DIGITS 0-9 per language (fallback when indic_numtowords lacks the language)
# --------------------------------------------------------------------------
_deva_dig = ["शून्य","एक","दो","तीन","चार","पाँच","छह","सात","आठ","नौ"]
DIGITS = {
"hi":_deva_dig,"brx":_deva_dig,"doi":_deva_dig,
"mr":["शून्य","एक","दोन","तीन","चार","पाच","सहा","सात","आठ","नऊ"],
"ne":["शून्य","एक","दुई","तीन","चार","पाँच","छ","सात","आठ","नौ"],
"sa":["शून्यम्","एकम्","द्वे","त्रीणि","चत्वारि","पञ्च","षट्","सप्त","अष्ट","नव"],
"bn":["শূন্য","এক","দুই","তিন","চার","পাঁচ","ছয়","সাত","আট","নয়"],
"as":["শূন্য","এক","দুই","তিনি","চাৰি","পাঁচ","ছয়","সাত","আঠ","ন"],
"mni":["শূন্য","এক","দুই","তিন","চার","পাঁচ","ছয়","সাত","আট","নয়"],
"gu":["શૂન્ય","એક","બે","ત્રણ","ચાર","પાંચ","છ","સાત","આઠ","નવ"],
"pa":["ਸਿਫ਼ਰ","ਇੱਕ","ਦੋ","ਤਿੰਨ","ਚਾਰ","ਪੰਜ","ਛੇ","ਸੱਤ","ਅੱਠ","ਨੌਂ"],
"or":["ଶୂନ୍ୟ","ଏକ","ଦୁଇ","ତିନି","ଚାରି","ପାଞ୍ଚ","ଛଅ","ସାତ","ଆଠ","ନଅ"],
"ta":["பூஜ்ஜியம்","ஒன்று","இரண்டு","மூன்று","நான்கு","ஐந்து","ஆறு","ஏழு","எட்டு","ஒன்பது"],
"te":["సున్నా","ఒకటి","రెండు","మూడు","నాలుగు","ఐదు","ఆరు","ఏడు","ఎనిమిది","తొమ్మిది"],
"kn":["ಸೊನ್ನೆ","ಒಂದು","ಎರಡು","ಮೂರು","ನಾಲ್ಕು","ಐದು","ಆರು","ಏಳು","ಎಂಟು","ಒಂಬತ್ತು"],
"ml":["പൂജ്യം","ഒന്ന്","രണ്ട്","മൂന്ന്","നാല്","അഞ്ച്","ആറ്","ഏഴ്","എട്ട്","ഒമ്പത്"],
}

# --------------------------------------------------------------------------
# Acronyms: letter-type (auto-spelled from LETTERS) + word-type (phonetic)
# --------------------------------------------------------------------------
LETTER_ACR = ["GST","GSTIN","DSC","TDS","ITR","LLP","ROC","MCA","MSME","AOA","MOA",
              "NOC","IEC","ESI","PF","HUF","FSSAI","UPI","EMI","NRI","TCS","CIN",
              "OTP","KYC","IFSC","RBI","SMS","IRDAI","OPC","DGFT","TM","IP","NGO",
              "AI"]  # say-as-letters so TTS never voices "AI" as the word "ayee"
# Word-type acronyms: explicit per-SCRIPT native forms (the English /æ/ etc. is
# written differently per script — Tamil பான் vs Hindi पैन — so a single phonetic
# can't serve all). Tamil is taken from the audited existing lexicon below.
WORD_ACR_BY_SCRIPT = {
 "deva": {"PAN":"पैन","TAN":"टैन","DIN":"डिन","NEFT":"नेफ़्ट","UDIN":"यू डिन","AADHAAR":"आधार","AADHAR":"आधार"},
 "beng": {"PAN":"প্যান","TAN":"ট্যান","DIN":"ডিন","NEFT":"নেফ্ট","UDIN":"ইউ ডিন","AADHAAR":"আধার","AADHAR":"আধার"},
 "gujr": {"PAN":"પૅન","TAN":"ટૅન","DIN":"ડિન","NEFT":"નેફ્ટ","UDIN":"યુ ડિન","AADHAAR":"આધાર","AADHAR":"આધાર"},
 "guru": {"PAN":"ਪੈਨ","TAN":"ਟੈਨ","DIN":"ਡਿਨ","NEFT":"ਨੇਫ਼ਟ","UDIN":"ਯੂ ਡਿਨ","AADHAAR":"ਆਧਾਰ","AADHAR":"ਆਧਾਰ"},
 "orya": {"PAN":"ପାନ","TAN":"ଟାନ","DIN":"ଡିନ","NEFT":"ନେଫ୍ଟ","UDIN":"ୟୁ ଡିନ","AADHAAR":"ଆଧାର","AADHAR":"ଆଧାର"},
 "telu": {"PAN":"పాన్","TAN":"టాన్","DIN":"డిన్","NEFT":"నెఫ్ట్","UDIN":"యు డిన్","AADHAAR":"ఆధార్","AADHAR":"ఆధార్"},
 "knda": {"PAN":"ಪಾನ್","TAN":"ಟಾನ್","DIN":"ಡಿನ್","NEFT":"ನೆಫ್ಟ್","UDIN":"ಯು ಡಿನ್","AADHAAR":"ಆಧಾರ್","AADHAR":"ಆಧಾರ್"},
 "mlym": {"PAN":"പാൻ","TAN":"ടാൻ","DIN":"ഡിൻ","NEFT":"നെഫ്റ്റ്","UDIN":"യു ഡിൻ","AADHAAR":"ആധാർ","AADHAR":"ആധാർ"},
 # taml filled from the audited existing lexicon at build time.
}
# Per-(lang,ACR) exact-text overrides (script limitations / hand fixes).
LETTER_OVERRIDES = {
    ("ta","TDS"): "டி, டி, எஸ்",   # Tamil can't distinguish T/D; comma-separate to avoid fusion
}

# --------------------------------------------------------------------------
# Loanwords: phonetic spelling (Indian pronunciation), rendered per script.
# Tamil keeps its audited curated forms (loaded from the existing file).
# --------------------------------------------------------------------------
LOANWORDS = {  # english -> phonetic
"company":"kampeni","business":"bizines","partner":"paartnar","partners":"paartnars",
"director":"dairektar","directors":"dairektars","shareholder":"shaerhoholdar","shareholders":"shaerhoholdars",
"document":"daakyument","documents":"daakyuments","registration":"rejistraeshan","register":"rejistar",
"step":"step","plan":"plaan","account":"akaunt","form":"faarm","online":"aanlaain","website":"websaait",
"number":"nambar","apply":"aplaai","payment":"paemant","link":"link","service":"sarvis","tax":"taeks",
"file":"faail","filing":"faailing","status":"staetas","certificate":"sartifikaet","license":"laaisens",
"brand":"braand","process":"proses","details":"deetels","update":"apdaet","customer":"kastamar",
"balance":"baelans","sheet":"sheet","return":"ritarn","office":"aafis","address":"adres","email":"eemel",
"contact":"kaantaekt","okay":"okae","sir":"sar","madam":"maedam","trademark":"traedmaark","renewal":"rinyual",
"penalty":"penaalti","deadline":"dedlaain","rental":"rental","agreement":"agreemant","card":"kaard",
"bank":"baenk","loan":"lohn","profit":"profit",
# Gap-driven additions: these showed up in a real logged conversation and had
# no curated form, so they fell through to the rough auto-transliteration
# fallback (e.g. "photo" -> auto-rendered instead of a natural loanword).
"identity":"aidentiti","proof":"pruuf","passport":"paasport","voter":"vohtar",
"mobile":"mobail","photo":"photoh","driving":"draaiving","licence":"laaisens",
"signature":"signaechar",
# Document-flow vocabulary (pinned so it isn't left to IndicXlit's rough guess).
"no":"noh","objection":"abjekshan","incorporation":"inkaarparaeshan",
"partnership":"paartnarship","deed":"deed","size":"saaiz","photograph":"photograaf",
"statement":"stetmant","electricity":"ilektrisiti","bill":"bil","rent":"rent",
"upload":"aplohd","secure":"sikyuar","applicant":"aplikant","cancelled":"kaanseld",
"cheque":"chek","owner":"ohnar","aadhaar":"aadhaar",
}

# --------------------------------------------------------------------------
# Abugida renderer (mirrors tts_normalize_v3._translit_word_native)
# --------------------------------------------------------------------------
def render(word, rules):
    cons = {**rules["consonants"], **rules["digraph_consonants"]}
    vsign = rules["vowel_signs"]; ivow = rules["independent_vowels"]; vir = rules["virama"]
    ck_keys = sorted(cons, key=len, reverse=True)
    vk_keys = sorted(set(vsign) | set(ivow), key=len, reverse=True)
    w = word.lower(); out=[]; i=0; n=len(w)
    while i < n:
        ck = next((k for k in ck_keys if w.startswith(k,i)), None)
        if ck:
            base=cons[ck]; i+=len(ck)
            vk = next((k for k in vk_keys if w.startswith(k,i)), None)
            if vk is not None and vk in vsign:
                out.append(base.rstrip(vir)+vsign[vk]); i+=len(vk)
            else:
                out.append(base)
            continue
        vk = next((k for k in vk_keys if w.startswith(k,i)), None)
        if vk is not None and vk in ivow:
            out.append(ivow[vk]); i+=len(vk); continue
        i+=1
    return "".join(out)

def spell_letters(acr, script):
    L = LETTERS[script]
    return " ".join(L[ch] for ch in acr if ch in L)

# --------------------------------------------------------------------------
# Build the two files
# --------------------------------------------------------------------------
# Tamil ('ta') is the human-audited source of truth: read its curated loanwords
# and word-acronyms from the current files and preserve them (idempotent — a
# regen never disturbs audited Tamil).
existing_lex = json.load(open(REPO/"pronunciation_lexicon.json"))
existing_tr  = json.load(open(REPO/"transliteration_map.json"))
ta_curated_words = existing_tr["ta"]["words"]  # keep audited Tamil loanwords
# Tamil word-acronyms from the audited existing lexicon.
WORD_ACR_BY_SCRIPT["taml"] = {
    acr: existing_lex["ta"][acr]["text"]
    for acr in ("PAN","TAN","DIN","NEFT","UDIN","AADHAAR","AADHAR")
}

lexicon = {"_README": [
    "Language-keyed acronym/term pronunciation lexicon for TTS normalization.",
    "{ <lang>: { <TERM>: { 'say': 'word'|'letters', 'text': '<native rendering>' } } }",
    "Covers every language Indic Parler-TTS voices (speakers.json). Applied before",
    "auto Latin->native transliteration. Matching is whole-word, case-insensitive.",
    "GENERATION/VERIFICATION: Tamil ('ta') is human-audited. Letter-type acronyms in",
    "all languages are derived from each script's letter names; word-type acronyms",
    "(PAN/TAN/DIN/NEFT/UDIN/AADHAAR) are transliterated from a shared phonetic form.",
    "Non-Tamil entries are algorithmically generated and should get a native-ear pass;",
    "edit any 'text' value by hand to fix pronunciation — no code changes needed.",
]}
translit = {"_README": [
    "Language-keyed Latin->native transliteration + spell-out data.",
    "Per language: letters (A-Z spoken names), digits (0-9 fallback words),",
    "words (curated English loanword -> native), translit (abugida rules:",
    "consonants/digraph_consonants -> pure consonant, vowel_signs/independent_vowels,",
    "and the script's virama). The engine greedily combines C+V into one akshara.",
    "Vowel keys: a aa i ee u oo e ae o oh ai au (ee=long-i, oo=long-u, ae='cat'-vowel,",
    "e/ae=short/long-e, o/oh=short/long-o). Consonant keys lowercase; English t/d map",
    "RETROFLEX as Indians pronounce loanwords. Tamil words are human-audited; other",
    "languages' words are generated from a shared phonetic form (tune by ear).",
]}

for lang in ALL_LANGS:
    script = LANG_SCRIPT[lang]
    rules = ABUGIDA[script]
    # ---- lexicon ----
    entry = {}
    for acr in LETTER_ACR:
        txt = LETTER_OVERRIDES.get((lang,acr)) or spell_letters(acr, script)
        entry[acr] = {"say":"letters","text":txt}
    for acr, txt in WORD_ACR_BY_SCRIPT[script].items():
        entry[acr] = {"say":"word","text":txt}
    lexicon[lang] = entry
    # ---- transliteration map ----
    words = dict(ta_curated_words) if lang=="ta" else {en:render(ph,rules) for en,ph in LOANWORDS.items()}
    tr = {
        "letters": LETTERS[script],
        "digits": {str(i):DIGITS[lang][i] for i in range(10)},
        "words": words,
        "translit": {
            "virama": rules["virama"],
            "digraph_consonants": rules["digraph_consonants"],
            "consonants": rules["consonants"],
            "vowel_signs": rules["vowel_signs"],
            "independent_vowels": rules["independent_vowels"],
        },
    }
    translit[lang] = tr

# English block for the lexicon (letter-name spelling handled by expand_acronyms)
lexicon["en"] = existing_lex.get("en", {})

json.dump(lexicon, open(REPO/"pronunciation_lexicon.json","w"), ensure_ascii=False, indent=2)
json.dump(translit, open(REPO/"transliteration_map.json","w"), ensure_ascii=False, indent=2)
print(f"Wrote pronunciation_lexicon.json ({len(ALL_LANGS)} langs, "
      f"{len(LETTER_ACR)+7} acronyms each)")
print(f"Wrote transliteration_map.json ({len(ALL_LANGS)} langs, "
      f"{len(LOANWORDS)} loanwords each)")
