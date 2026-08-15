import json
import re
import pickle
import unicodedata
from rapidfuzz import fuzz
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Les dictionnaires mis à jour avec la Darija marocaine
TYPES_CAS_CLES = {
 
    # ─────────────────────────────────────────────────────────────────────
    "blessure_tete": [
        # Français — termes médicaux
        "tete", "crane", "cranien", "traumatisme cranien", "traumatisme cephalique",
        "commotion cerebrale", "commotion", "contusion cerebrale",
        "perte de connaissance", "inconscient", "evanoui",
        "saignement tete", "plaie cranienne", "plaie tete",
        "choc a la tete", "coup a la tete", "blessure cranienne",
        "hematome cerebral", "hemorragie cerebrale", "fracture crane",
        "traumatisme craniocephalique", "cerveau", "nuque",
        "coup de tete", "tete qui saigne", "bosse sur la tete",
        # Darija — variantes orthographiques complètes
        "raso kayssil bdam", "rasso kayssil ddam",
        "drba f ras", "drba f raso", "drba f rassha",
        "t9as f raso", "t9ass f raso", "t9as f rassha",
        "ta7 3ela rasso", "ta7 3la rasso", "ta7 3la raso",
        "t3ma", "t3ma w ta7", "t3ma w bqa mghyeb",
        "mghyeb", "ghyab 3no l3a9l", "faqed l3a9l",
        "raso mshokh", "raso mkassar", "rasso mkessar",
        "shokho f raso", "shokha f raso",
        "raso kaydir", "raso kaydor", "kaydir raso",
        "raso kayssil", "raso dmo kayssil",
        "t9as f 3ino", "t9as f wadno", "t9as f nifo",
        "t9as f raso f 3an9o", "3an9o mhawes",
        "ta7 men lfoq", "ta7 f drij", "ta7 f ddrij",
        "wajho msrokh", "wajho kayssil",
        # Variantes phonétiques darija
        "darba f ras", "darba f raso",
        "sokor fih", "ma9adch y7ess b rasso",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "detresse_respiratoire": [
        # Français
        "respire mal", "difficulte respiratoire", "detresse respiratoire",
        "asphyxie", "etouffement", "essoufflement", "ne respire plus",
        "souffle court", "manque d air", "suffocation",
        "dyspnee", "apnee", "bronchospasme",
        "respiration difficile", "respiration sifflante",
        "ne peut pas respirer", "haleter", "haleine courte",
        "lèvres bleues", "levres bleuies", "cyanose",
        "asthme", "crise d asthme", "asthmatique",
        "poumons", "bronches", "trachee",
        "gorge serree", "gorge qui se ferme",
        # Darija
        "ma kaytnafesch mzyan", "ma kaytnafesch mezyan",
        "so3oba f tanafoss", "so3oba f tnafoss",
        "kaynhej", "kaynhej bzzaf", "kaynhej mezyan machi",
        "mkhnou9", "mkhnouqa", "mkhnou9a",
        "kaytkhna9", "kaytkhna9 f tanafoss",
        "ma9adch ytnafas", "ma9adch ttnafas",
        "tnafoss s3ib", "tanafoss s3ib",
        "azmatik", "3ando azma", "3andha azma",
        "nefso t9t3at", "nefso kat9t3a",
        "fiha di9a", "fih di9a", "kayshaho di9a",
        "kaykhna9", "bda ytkhna9",
        "sadro kaydwi", "kaydwi f sadro",
        "nefso 9sir", "nefso 9sira",
        "sadro m7tou9", "sadro t9t3a",
        "sot f tanafoss", "sot f tnafoss",
        "kaytnafs b s3oba", "kaytnafs bsaa3ba",
        # Variantes
        "keschkoucha", "kachkoucha", "kashkocha", "kechkousha",
        "kaykchkach", "kaykashkach",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "crise_cardiaque": [
        # Français
        "douleur thoracique", "douleur poitrine", "oppression thoracique",
        "infarctus", "infarctus du myocarde", "crise cardiaque",
        "malaise cardiaque", "poitrine", "thorax",
        "coeur", "serrement poitrine", "bras gauche douleur",
        "douleur bras gauche", "radiation epaule",
        "essoufflement repos", "sueurs froides",
        "palpitations", "arythmie", "tachycardie",
        "angine poitrine", "angor",
        "nausee douleur poitrine", "vomir et douleur poitrine",
        "coeur qui bat vite", "coeur qui bat fort",
        "battement irregulier", "coeur s emballe",
        "syncope cardiaque", "malaise vagal",
        # Darija
        "9albo kaydrb bjehd", "9albo kaydreb b je7d",
        "skta 9albiya", "sktta 9albiya",
        "nkhza f l9lb", "nkhza f lguelb",
        "9albo kaywja3o", "9albo kaywaj3o",
        "drba f lguelb", "darba f lguelb",
        "tzyra f sdr", "tziira f sdar",
        "9albo waqef", "9albo w9ef",
        "9albo bda ydir", "9albo bda ydwi",
        "sdrih kaydrb bjhd", "sdrih kaydreb bzaf",
        "9albo kaytrakel", "9albo dir chay",
        "sdrih kaywja3o", "sdrih kat7asso",
        "kayyajj", "bda yyajj",
        "3ando ma9ass f sdrih", "3ando 7ra9a f sdrih",
        "9albo b9a w9f", "9alb w9ef",
        "fih lguelb", "3ando mochkila f lguelb",
        # Variantes
        "wja3 lguelb", "wja3 f 9albo",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "accident": [
        # Français
        "accident voiture", "accident de voiture",
        "collision", "percute", "carambolage",
        "accident de la route", "accident circulation",
        "renverse", "renversi", "ecrase",
        "voiture", "moto", "camion", "velo",
        "chute moto", "tombe moto", "tombe velo",
        "chute", "tombe", "glisse",
        "pieton renverse", "pieton frappe",
        "sortie de route", "derapage",
        "passager blesse", "conducteur blesse",
        "airbag declenche", "vehicule accidente",
        "polytraumatise", "traumatise multiple",
        "ecrasement", "coincé dans vehicule",
        # Darija
        "kssida", "aksida", "ksside",
        "kssida dial tomobil", "aksida dial motor",
        "madrob f rejlo", "madroub f rejlih",
        "tla7 men lmotor", "t9la3 men lmotor",
        "derbato tomobil", "derbato ttomobil",
        "derbo motor", "derbah motor",
        "mharess", "mharssa",
        "mafdo3", "mafdo3a",
        "m9asse7 f yedih", "m9asse7 f yeddih",
        "ketfo mefkok", "ketfo mfkouk",
        "ta7 men ddraja", "ta7 men lmotor",
        "tomobil darbato", "motor darbah",
        "kssida f triq", "f kssida",
        "3endih kssida", "3endo kssida",
        "ta7 f kssida", "wqa3 f kssida",
        "rejlo mkassar", "yeddo mkassar",
        "rasho tsdam", "tsdam f lyar",
        # Variantes
        "3arbiya darbato", "darbato 3arbiya",
        "hit by car", "renversé par voiture",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "agression": [
        # Français
        "agression", "agresse", "agressé",
        "bagarre", "rixe", "conflit violent",
        "coup de couteau", "poignarde", "poignarder",
        "arme blanche", "couteau", "arme",
        "violence", "coups et blessures",
        "coups de poing", "coups de pied",
        "matraque", "barre de fer",
        "tir", "balle", "fusil",
        "strangulation", "etranglé", "etranglement",
        "morsure", "brulure cigarette",
        "violence conjugale", "violences familiales",
        "ventre coup", "flanc coup",
        # Darija
        "chefar", "tchffar", "tchfar",
        "derbo cheffar", "darboh chefar",
        "tgrissa", "t9rissa",
        "ttkhasser f wajho", "tkhasser wajho",
        "drboh b hajra", "derboh b 7ajra",
        "t3daw 3lih", "t3adaw 3lih",
        "madroub b mous", "madrob b mous",
        "derboh b janwya", "darboh b janwiya",
        "darboh b zarwata", "drboh b zarwata",
        "tkhribo wajho", "tkharbo 3lih",
        "t3adaw 3lich", "t3adaw 3liha",
        "darboh f krcho", "derboh f krch",
        "6a7o 3lih", "ta7o 3lih bzzaf",
        "darbouh b 9ta3", "darbouh b 7dida",
        "stabbed", "darboh b mous f krcho",
        "darbouh bzzaf", "drboh bzzaf",
        # Variantes
        "ttharrak 3lih", "tharrak 3liha",
        "3ado 3lih", "w9a3o 3lih",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "accouchement": [
        # Français
        "accouchement", "accoucher", "en train d accoucher",
        "contractions", "contractions rapprochees",
        "travail", "en travail", "entree en travail",
        "grossesse", "enceinte", "femme enceinte",
        "bebe", "naissance", "naitre",
        "rupture poche des eaux", "poche des eaux crevee",
        "col ouvert", "dilatation",
        "femme qui accouche", "parturiente",
        "sage femme", "maternite urgente",
        "bebe qui sort", "tete du bebe",
        "cordon ombilical", "placenta",
        "saignement grossesse", "hemorragie obstetricale",
        "pre eclampsie", "eclampsia",
        "fausse couche", "avortement spontane",
        # Darija
        "hamla", "7amla", "7amil",
        "katwled", "kattweld", "bdat ttweld",
        "9rib tawled", "9rib ttweld",
        "wje3 dial lawlada", "wja3 dyal lawlada",
        "jaha lwaje3", "ja liha lwa9t",
        "7amla w kaytwajem", "7amla w jaha lwaje3",
        "l9ded jah", "ja liha l9ded",
        "lma ta7 minha", "lma tta7 minha",
        "ras lma9lod bda ytban", "bda ytban raso",
        "dayra wje3 bzzaf f l3oda",
        "dayra wje3 f tniya", "dayra wje3 bzzaf",
        "btha kat7em", "kaykhrojja",
        "3ando blad", "3andha blad",
        "blad hajja ttla3",
        # Variantes
        "kattwled", "ghadi ttweld",
        "w9t lwilada", "7in lwilada",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "brulure": [
        # Français
        "brulure", "brule", "brulé", "brulee",
        "feu", "flamme", "incendie",
        "eau chaude", "vapeur", "liquide bouillant",
        "acide", "produit chimique",
        "brulee au visage", "brulure main",
        "brulure profonde", "brulure etendue",
        "peau qui cloque", "cloques",
        "brulure electrique", "electrocution",
        "brulure soleil", "coup de soleil grave",
        "brulure 2eme degre", "brulure 3eme degre",
        "carbonise", "flamme sur vetements",
        "vetements en feu",
        # Darija
        "t7ra9", "t7araq", "t7ra9at",
        "7r9a", "7ar9a", "7raq",
        "7r9o lma tayb", "7ra9o lma tayb",
        "tkhwa 3lih lma tayb", "tkhwa 3liha lma tayb",
        "ma7ro9", "ma7ro9a", "m7ar9a",
        "mahro9 bel 3afya", "m7arqa bel 3afya",
        "7ra9o lma s7oun", "7ar9o s7oun",
        "da7 3lih lma s7oun",
        "ta7 3lih li9ar", "3afya f jildo",
        "bda ytwa3ar jildo", "jildo bda ytwa3ar",
        "3afya f yeddih", "3afya f wajho",
        "m7roq b acide", "m7roqa b materia kimyawiya",
        "m7roq b korant", "m3arwat b korant",
        # Variantes
        "ka7raqo", "3afya darbato",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "fracture": [
        # Français
        "fracture", "os casse", "os fracture",
        "deformation membre", "deformation",
        "entorse grave", "entorse importante",
        "fracture ouverte", "os qui sort",
        "membre casse", "bras casse", "jambe cassee",
        "cheville cassee", "poignet casse",
        "cote cassee", "cotes cassees",
        "bassin fracture", "hansche",
        "colonne vertebrale", "vertebre",
        "membre impossible bouger", "ne peut pas bouger",
        "gonflement important", "oedeme membre",
        "craquement os", "craquement entendu",
        # Darija
        "thres", "mhras", "mhrass",
        "fdi3", "tfde3", "fde3",
        "mkhla3", "tkhle3", "khle3",
        "rjlo tlewat", "rjlih tlewat",
        "fkhlo tfskh", "fkhdih tfskh",
        "3dawmo mhras", "3admo mkassar",
        "3admo t7res", "3admo t7ress",
        "yeldo mkassar", "yeldo mhras",
        "ma9adch y7rek rjlih", "ma9adch y7rek yeddih",
        "rjlih kha3", "yeddo kha3",
        "kha3 l3dam", "t7res l3dam",
        "gbso kayhtaj", "kayhtaj gbso",
        "yeddih fde3at", "rjlih fde3at",
        # Variantes
        "msakhar l3dam", "tha9el y7rek",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "epilepsie": [
        # Français
        "convulsion", "convulsions", "crise epilepsie",
        "epilepsie", "epileptique",
        "tremblement corps entier", "tremblement violent",
        "convulse", "convulser",
        "secousse", "secousses",
        "morsure langue", "se mord la langue",
        "perd connaissance tremblement",
        "yeux revulsés", "yeux retournes",
        "mousse bouche", "ecume bouche",
        "crise tonico clonique",
        "etat de mal epileptique",
        "crise repetee", "crises repetees",
        "rigidite corps", "corps rigide",
        # Darija
        "kaytrakel", "kaytarkel", "kaytarkal",
        "masro3", "msar3a", "masro3a",
        "kayfarkel", "kaytfarkel",
        "kaytr3d", "kaytr3ad", "bda ytr3ad",
        "3ad lssano", "qta3 lssano", "3ad lsano",
        "3inih ma9lobin", "3inio ma9lobin",
        "kaykhrej lih rghwa men fmo", "kaykhrej rghwa men fmmo",
        "kachkoucha", "kchkoucha", "kashkocha",
        "kechkousha", "kachkouche",
        "bda yfarkel", "bda ytarkel",
        "bda ykachkach", "kaytkachkach",
        "jat lih kachkoucha", "ja lih sara3",
        "sara3", "3ando sara3",
        "lssano tqt3", "9ta3 lssano",
        "3ynio 3awdo", "3ynio dar", "3inih daro",
        # Variantes
        "7awwalt 3lih 3ynio", "rdad 3lih",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "intoxication": [
        # Français
        "intoxication", "empoisonnement",
        "produit toxique", "substance toxique",
        "ingestion produit", "avale produit",
        "vomit", "vomissement", "vomi",
        "nausee", "nausees",
        "intoxication alimentaire", "toxi infection",
        "drogue", "surdosage", "overdose",
        "medicaments avalés", "trop de medicaments",
        "alcool intoxication", "alcool fort",
        "champignons toxiques", "plante toxique",
        "gaz", "monoxyde carbone",
        "produit menager avale",
        "javel avale", "produit nettoyage avale",
        "pesticide", "insecticide",
        "diarrhee vomissement fievre",
        # Darija
        "tsemam", "tssemam", "t semam",
        "masmoum", "masmouma",
        "kla chi 7aja khasra", "kla chi 7aja khassra",
        "kla chi haja faseda", "kla 7aja fasda",
        "cherb javel", "cherb jabel",
        "kla chi haja mssmouma", "kla mssmoum",
        "tkhna9 blgaz", "t7na9 blgaz",
        "cherb bzzaf", "sherb bzzaf",
        "kla chi mzyan machi", "kla 7aja machi mzyana",
        "sda3 w tkrr3", "tkrr3 bzzaf",
        "kaytkrr3", "kattkrr3",
        "kla chi f shig", "kla 7aja f shi9",
        "3ando tsmum", "ja lih tsmum",
        "mni kla bdat lih issba7", "bda ytqayya3",
        # Variantes
        "intoxiqué", "empoisonné",
        "tharba7 rasso", "rasso kaydur",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "diabete": [
        # Français
        "hypoglycemie", "hyperglycemie",
        "glycemie basse", "glycemie haute",
        "diabete", "diabetique",
        "sucre bas", "sucre eleve",
        "insuline", "injection insuline",
        "coma diabetique", "malaise diabetique",
        "tremblement hypoglycemie",
        "sueurs hypoglycemie", "transpiration excessive",
        "confusion diabete", "perte connaissance diabete",
        "ketoacidose", "coma hyperglycemique",
        "a mange depuis longtemps", "n a pas mange",
        "n a pas pris insuline",
        # Darija
        "tla3 lih ssokar", "tla3 lih s sokar",
        "hbat lih ssokar", "hbat lih s sokar",
        "merid b sekar", "merid b sokar",
        "fih ssokar", "fih sekar",
        "kaydreb lanssoline", "kayakhod anssoline",
        "ta7 lih ssokar", "ta7 lih sekar",
        "3ando sokar", "3ando sekar",
        "bda yrja3 rasso", "kaytrja3 rasso",
        "ma9adch y3ref fin huwa", "ma9adch y3raf fin huwa",
        "ma kla walou", "ma kla walo",
        "makla mawal ma kla shi",
        "9albo kayrja3", "bda yrja3",
        "ma khedch anssoline", "mansich linsoline",
        # Variantes
        "s sokar ta7", "sokar tla3 lih bzzaf",
    ],
 
    # ─────────────────────────────────────────────────────────────────────
    "malaise_general": [
        # Français
        "malaise", "malaise general", "malaise vagal",
        "faiblesse", "fatigue extreme",
        "vertiges", "tete qui tourne",
        "perdu connaissance", "evanoui",
        "chute sans raison", "tombe sans raison",
        "fievre forte", "fievre elevee",
        "fievre 40", "fievre 39",
        "tremblements fievre",
        "maux de tete", "migraine",
        "deshydratation", "deshydrate",
        "coup de chaleur", "insolation",
        "syncope", "lipothymie",
        # Darija
        "ta7 fih", "ta7 fiha", "ta7",
        "rasso kaydur", "rasso kaydour",
        "dokha", "3ando dokha",
        "3ando skhana", "3andha skhana",
        "skhana qliba", "skhana bzzaf",
        "ma9adch y9dar y9oum", "ma9adch t9dar t9um",
        "da3if", "da3ifa",
        "ghalbo", "kayghlob 3lih",
        "rasso ydur", "kaydir rasso",
        "ta7 men ghir sabab", "ta7 men ghir sh7al",
        "sha9 shi", "bda ysha9",
        "3ando khadar", "3andha khadar",
        # Variantes
        "halto machi mzyana", "7alto machi mezyana",
    ],
}
 
# ═══════════════════════════════════════════════════════════════════════════
# DICTIONNAIRE NIVEAUX D'URGENCE
# ═══════════════════════════════════════════════════════════════════════════
 
URGENCE_CLES = {
 
    "critique": [
        # Français
        "arret cardiaque", "arret du coeur",
        "ne respire plus", "plus de respiration",
        "coma", "dans le coma",
        "inconscient", "inconsciente", "sans connaissance",
        "saigne abondamment", "hemorragie massive",
        "hemorragie", "perd beaucoup de sang",
        "convulsions continues", "convulsions repetees",
        "arret respiratoire", "apnee",
        "s etouffe", "etouffement total",
        "pulsations nulles", "pouls absent",
        "cyanose totale", "levres bleues",
        "tension arterielle effondrée", "choc",
        "choc septique", "choc anaphylactique",
        "polytraumatise grave", "multiples fractures",
        "brulure 3eme degre etendue",
        "ne reagit pas", "pas de reaction",
        "pupilles fixes", "pupilles dilatees",
        # Darija
        "9albo w9f", "9alb w9ef",
        "dem bzaf", "bzzaf dem",
        "m9to3a lih", "m9tou3 lih dem",
        "kaymot", "ghayymot", "ghaymot",
        "kay7tader", "kay t7ader",
        "koma", "f koma",
        "ma kaytnafesch", "ma kaytnafesch khlass",
        "dem kayssil bzzaf", "dem ma waqfch",
        "9albo w9ef khllas", "w9f 9albo",
        "lba9i ma3ndouch", "ma3ndouch lba9i",
        "3inih morhyin", "3ynio mdi7in",
        "ma kayhessch b walou", "ma kayhessech b walo",
        "mghyeb w ma kayhessech",
        "9albo t7arrak machi mzyan",
    ],
 
    "eleve": [
        # Français
        "perte de connaissance", "evanoui",
        "difficulte respiratoire grave", "respire difficilement",
        "douleur intense", "douleur severe",
        "douleur insupportable", "douleur 9 sur 10",
        "saigne", "saignement",
        "fracture ouverte", "os qui sort",
        "brulure severe", "brulure etendue",
        "respire mal", "essouffle",
        "douleur thoracique", "oppression thoracique",
        "convulsions", "crise epilepsie",
        "paralysie", "bras paralysé",
        "confusion mentale", "desoriente",
        "etat de choc", "choc traumatique",
        "tension tres basse", "tension 8",
        "vomissement sang", "crache sang",
        "urine sang",
        # Darija
        "mkhnou9", "mkhnou9a",
        "kayssil bdam", "kayssil d dem",
        "ghare9", "ghare9a",
        "7r9a s3iba", "7r9a bzzaf",
        "madrob fras", "madrob f rasho",
        "bda yrja3 rasso", "kaytrja3 rasso",
        "ma9adch y9dar ytkellam", "ma9adch tkellam",
        "ma9adch y3ref fin huwa",
        "wje3 bzzaf", "kaytwajem bzzaf",
        "dem kaykhrej men fmmo",
        "loun tghayyer", "lounou tghayyer",
        "3inih ma9lobin", "3inih mhawsin",
        "ma9adch y7ess b yeddih", "ma7essech b rjlih",
    ],
 
    "moyen": [
        # Français
        "douleur", "douleur moderee",
        "vomissement", "vomissements",
        "fievre", "temperature elevee",
        "mal au ventre", "douleur abdominale",
        "malaise", "malaise leger",
        "vomit", "nausee",
        "traumatisme leger", "contusion",
        "entorse", "foulure",
        "blessure superficielle", "plaie legere",
        "coupure", "egratigure",
        "tete qui tourne",
        "faiblesse", "fatigue",
        "tension basse",
        # Darija
        "madrob", "madrouba",
        "m9asse7", "m9assah",
        "mharess", "mharssa",
        "skhaf", "3ando skhaf",
        "ta7 lih tension", "ta7 lih ttansion",
        "ta7 lih sekar", "ta7 lih sokar",
        "kaywja3o", "kaywajj3o",
        "dayir wje3", "dayra wja3",
        "rasso kaydur chwiya", "dokha chwiya",
        "machi mzyan bzzaf", "machi bkhir",
        "kaytkarrr3", "kaytkarr3 chwiya",
        "7anno", "bda y7ann",
        "bda ytghayyer 3lih",
    ],
 
    "faible": [
        # Français
        "leger", "legere",
        "stable", "etat stable",
        "regulier", "blessure legere",
        "bobologie", "bobo",
        "plaie superficielle", "eraflure",
        "douleur legere", "gene",
        "cheville tordue", "entorse legere",
        "mal de tete leger", "migraine legere",
        "tension normale basse",
        "pas urgent", "peut attendre",
        # Darija
        "mafdo3", "mafdo3a",
        "m9asse7 chwiya", "m9assah chwiya",
        "tajre7", "tajre7 chwiya",
        "dokha", "dokha chwiya",
        "halto masta9era", "7alto mastaqera",
        "machi khtir", "machi khtr",
        "wje3 chwiya", "kaywja3o chwiya",
        "bkhir nssbi", "bkhir shwiya",
        "ma kain walou khtir", "ma kayn walo khtir",
        "yemchi yemchi",
    ],
}
 
# ═══════════════════════════════════════════════════════════════════════════
# PRIORITÉ DE DÉTECTION — ordre de traitement
# ═══════════════════════════════════════════════════════════════════════════
 
PRIORITE_TYPES_CAS = [
    "blessure_tete",
    "crise_cardiaque",
    "detresse_respiratoire",
    "epilepsie",
    "accident",
    "brulure",
    "accouchement",
    "fracture",
    "agression",
    "intoxication",
    "diabete",
    "malaise_general",
]
 
# ═══════════════════════════════════════════════════════════════════════════
# CORRECTIONS ORTHOGRAPHIQUES DARIJA — pour rapidfuzz
# ═══════════════════════════════════════════════════════════════════════════
 
CORRECTIONS_DARIJA = {
    # Épilepsie
    "kachkoucha": ["kachkouche", "kashkocha", "kechkousha", "kchkoucha",
                   "kachkucha", "kchkucha", "kackoucha", "cachcoucha",
                   "kachkousha", "kashkoucha", "kachkoocha"],
    # Cœur
    "9albo": ["qalbo", "9elbo", "galbo", "kalbo", "9albu"],
    # Respiration
    "kaytnafesch": ["katnafesch", "kaytnafish", "ma ytnafasch"],
    # Tête
    "raso": ["rasho", "rasio", "rasso"],
    # Accident
    "kssida": ["aksida", "ksida", "assida", "xida"],
    # Sang
    "bdam": ["ddam", "d dam", "b dam"],
    # Convulsions
    "kaytrakel": ["kaytarkel", "kaytrkal", "kaytarkal"],
}
 
# ═══════════════════════════════════════════════════════════════════════════
# MOTS-CLÉS NÉGATIFS — réduire les faux positifs
# ═══════════════════════════════════════════════════════════════════════════
 
NEGATIFS = {
    "pas de blessure",
    "aucune blessure",
    "pas de douleur",
    "pas de saignement",
    "recupere", "recuperé",
    "stable maintenant",
    "allait bien",
    "ma fihch walou",
    "bkhir daba",
    "kaydir mzyan",
}
 
# ═══════════════════════════════════════════════════════════════════════════
# STATISTIQUES DE LA BIBLIOTHÈQUE
# ═══════════════════════════════════════════════════════════════════════════
 
def stats_bibliotheque():
    total_types = sum(len(v) for v in TYPES_CAS_CLES.values())
    total_urgences = sum(len(v) for v in URGENCE_CLES.values())
    print("=" * 55)
    print("STATISTIQUES DE LA BIBLIOTHÈQUE NLP")
    print("=" * 55)
    for k, v in TYPES_CAS_CLES.items():
        fr = sum(1 for w in v if all(c.isascii() for c in w))
        da = len(v) - fr
        print(f"  {k:<25} {len(v):>3} mots  (FR:{fr} / DA:{da})")
    print("-" * 55)
    print(f"  TOTAL types de cas       : {total_types} mots-clés")
    print(f"  TOTAL niveaux d'urgence  : {total_urgences} mots-clés")
    print(f"  TOTAL GÉNÉRAL            : {total_types + total_urgences} mots-clés")
    print("=" * 55)
 
 
if __name__ == "__main__":
    stats_bibliotheque()

CHEMIN_MODELE_SK_CAS     = Path(__file__).with_name("nlp_sk_type_cas.pkl")
CHEMIN_MODELE_SK_URGENCE = Path(__file__).with_name("nlp_sk_urgence.pkl")

_MODELES_SK = {}


def _templates_apprentissage():
    return [
        "{mot}",
        "patient avec {mot}",
        "cas de {mot}",
        "suspicion de {mot}",
        "symptomes de {mot}",
        "se plaint de {mot}",
        "description {mot}",
        "presence de {mot}",
        "{mot} present",
    ]


def _generer_dataset_apprentissage(dictionnaire):
    textes = []
    labels = []

    for etiquette, mots_cles in dictionnaire.items():
        mots_utilises = [normaliser_texte(mot) for mot in mots_cles[:10]]
        mots_utilises = [mot for mot in mots_utilises if mot]

        for mot in mots_utilises:
            for template in _templates_apprentissage():
                textes.append(template.format(mot=mot))
                labels.append(etiquette)

            textes.extend([
                f"patient {mot}",
                f"urgence {mot}",
                f"douleur {mot}",
                f"signes de {mot}",
            ])
            labels.extend([etiquette] * 4)

    return textes, labels


def _charger_modele_sk(chemin_modele):
    if chemin_modele.exists():
        try:
            with open(chemin_modele, "rb") as fichier:
                return pickle.load(fichier)
        except Exception:
            return None
    return None


def _entrainer_modele_sk(chemin_modele, dictionnaire):
    textes, labels = _generer_dataset_apprentissage(dictionnaire)
    if not textes:
        return None

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(textes, labels)

    with open(chemin_modele, "wb") as fichier:
        pickle.dump(pipeline, fichier)

    return pipeline


def _obtenir_modele_sk(cle_modele, chemin_modele, dictionnaire):
    if cle_modele in _MODELES_SK:
        return _MODELES_SK[cle_modele]

    modele = _charger_modele_sk(chemin_modele)
    if modele is None:
        modele = _entrainer_modele_sk(chemin_modele, dictionnaire)

    _MODELES_SK[cle_modele] = modele
    return modele


def _predire_avec_sk(texte_normalise, cle_modele, chemin_modele, dictionnaire):
    modele = _obtenir_modele_sk(cle_modele, chemin_modele, dictionnaire)
    if modele is None:
        return None

    probabilites = modele.predict_proba([texte_normalise])[0]
    classes = modele.classes_
    indice_meilleur = probabilites.argmax()
    return classes[indice_meilleur], float(probabilites[indice_meilleur])
def normaliser_texte(texte):
    texte = unicodedata.normalize("NFKD", texte or "")
    texte = "".join(
        caractere for caractere in texte if not unicodedata.combining(caractere)
    )
    texte = texte.lower()
    texte = re.sub(r"[^a-z0-9\s]", " ", texte)
    return re.sub(r"\s+", " ", texte).strip()


SEUIL_SIMILARITE = 80  # 0-100, plus c'est haut plus c'est strict


def _mots_similaires(mot_texte, mot_expression):
    """Tolère les variantes orthographiques (kachkoucha / kashkocha / kechkousha)"""
    if mot_texte == mot_expression:
        return True
    if len(mot_texte) < 4 or len(mot_expression) < 4:
        return False
    return fuzz.ratio(mot_texte, mot_expression) >= SEUIL_SIMILARITE


def compter_occurrences(texte_normalise, expression):
    if not expression:
        return 0

    expression = normaliser_texte(expression)
    if not expression:
        return 0

    mots_texte = texte_normalise.split()
    mots_expression = expression.split()

    if len(mots_expression) > 1:
        if len(mots_texte) < len(mots_expression):
            return 0

        # Essai 1 : ordre exact (fenêtre glissante)
        for index in range(len(mots_texte) - len(mots_expression) + 1):
            fenetre = mots_texte[index : index + len(mots_expression)]
            if all(_mots_similaires(mot_t, mot_e) for mot_t, mot_e in zip(fenetre, mots_expression)):
                return 1

        # Essai 2 : pour les expressions de 2 mots seulement, tolérer l'ordre inversé
        if len(mots_expression) == 2:
            mots_expression_inverse = list(reversed(mots_expression))
            for index in range(len(mots_texte) - 1):
                fenetre = mots_texte[index : index + 2]
                if all(_mots_similaires(mot_t, mot_e) for mot_t, mot_e in zip(fenetre, mots_expression_inverse)):
                    return 1

        return 0

    occurrences = sum(1 for mot in mots_texte if _mots_similaires(mot, expression))
    return occurrences

    mots_texte = texte_normalise.split()
    occurrences = sum(1 for mot in mots_texte if mot == expression)

    if occurrences > 0 or len(expression) < 4:
        return occurrences

    racine = expression[:4]
    return sum(
        1
        for mot in mots_texte
        if len(mot) >= 4 and (mot.startswith(racine) or expression.startswith(mot[:4]))
    )


def classer_texte(texte):
    texte_normalise = normaliser_texte(texte)

    mots_detectes = []

    for type_cas, mots_cles in TYPES_CAS_CLES.items():
        for mot in mots_cles:
            if compter_occurrences(texte_normalise, mot):
                mots_detectes.append(mot)

    prediction_type = _predire_avec_sk(
        texte_normalise, "type_cas", CHEMIN_MODELE_SK_CAS, TYPES_CAS_CLES
    )
    prediction_urgence = _predire_avec_sk(
        texte_normalise, "urgence", CHEMIN_MODELE_SK_URGENCE, URGENCE_CLES
    )

    score_cas = {}
    for type_cas, mots_cles in TYPES_CAS_CLES.items():
        score = 0
        for mot in mots_cles:
            score += compter_occurrences(texte_normalise, mot)
        score_cas[type_cas] = score

    meilleur_type = (
        max(
            score_cas,
            key=lambda type_cas: (
                score_cas[type_cas],
                (
                    -PRIORITE_TYPES_CAS.index(type_cas)
                    if type_cas in PRIORITE_TYPES_CAS
                    else -999
                ),
            ),
        )
        if score_cas
        else "malaise"
    )
    score_max_type = score_cas.get(meilleur_type, 0)

    # Le dictionnaire est prioritaire s'il a une détection nette (score >= 1, pas d'ambiguïté)
    scores_tries = sorted(score_cas.values(), reverse=True)
    detection_dictionnaire_claire = (
        score_max_type >= 1
        and (len(scores_tries) < 2 or scores_tries[0] > scores_tries[1])
    )

    if detection_dictionnaire_claire:
        confiance_type = min(100, 55 + score_max_type * 15)
    elif prediction_type and prediction_type[1] >= 0.55:
        meilleur_type = prediction_type[0]
        confiance_type = round(prediction_type[1] * 100)
    else:
        if score_max_type <= 0:
            meilleur_type = "malaise"
        confiance_type = min(100, 40 + score_max_type * 20)

    score_urgence = {}
    for niveau, mots_cles in URGENCE_CLES.items():
        score = 0
        for mot in mots_cles:
            score += compter_occurrences(texte_normalise, mot)
        score_urgence[niveau] = score

    if prediction_urgence and prediction_urgence[1] >= 0.45:
        niveau_urgence = prediction_urgence[0]
        confiance_urgence = round(prediction_urgence[1] * 100)
    else:
        if score_urgence.get("critique", 0) > 0:
            niveau_urgence = "critique"
        else:
            niveau_urgence = (
                max(score_urgence, key=score_urgence.get) if score_urgence else "faible"
            )
            if score_urgence.get(niveau_urgence, 0) <= 0:
                niveau_urgence = "faible"

        confiance_urgence = min(100, 35 + score_urgence.get(niveau_urgence, 0) * 20)

    return {
        "type_cas": meilleur_type,
        "niveau_urgence": niveau_urgence,
        "confiance_type": confiance_type,
        "confiance_urgence": confiance_urgence,
        "mots_detectes": mots_detectes[:8],
        "texte_normalise": texte_normalise,
    }