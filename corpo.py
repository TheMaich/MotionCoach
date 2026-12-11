"""Exercises without equipment: football (calcetto) warm-up, shoulder strength, squats, and
stretching and yoga lying or kneeling on the floor. Plus the routines built from them.

Holds work like the standing poses (poses.PoseAnalyzer); repetitions like the dumbbell ones
(dumbbell.RepAnalyzer) with nothing in the hands. Seen from the side, one half of the body is
hidden, so symmetric poses are checked with measures that do not depend on which half faces
the camera (the larger or smaller of the two sides).
"""
import poses
from dumbbell import _rep, _steps
from poses import C, ELBOWS_STRAIGHT, KNEES_STRAIGHT, TORSO_UP, _ex
from lingua import T

CALCETTO, SPALLE, SQUAT, TERRA = "Calcetto", T("Spalle"), T("Squat"), T("A terra")
FLOOR = T("di lato, tutto il corpo nel quadro")
LYING = C(T("Sdraiato sulla schiena"), "torso", 70, 110, 20, T("Sdraiati sulla schiena"), T("Sdraiati sulla schiena"),
          w=0.5, hl=("torso",))

CORPO_EXERCISES = [
    # ------------------------------------------------------------ football warm-up
    _rep("jumping_jack", T("Jumping jack"), T("di fronte"),
         T("Saltella aprendo le gambe e portando le braccia tese sopra la testa, poi torna a piedi uniti "
         "e braccia lungo i fianchi. Atterra morbido sugli avampiedi."),
         T("In piedi, piedi uniti e braccia lungo i fianchi: parti quando sei pronto"),
         ("sh_min", 20, 150, 0.75, T("Braccia in alto"), T("Porta le braccia più in alto, sopra la testa")),
         [(C(T("Gambe aperte"), "stance", 0.5, None, 0.3, T("Apri anche le gambe quando alzi le braccia"), unit="%",
             hl=("ankles",)), "peak")], reps=20, group=CALCETTO, gear=""),
    _rep("skip_alto", T("Skip alto"), "di lato",
         T("Corsa sul posto portando le ginocchia in alto, all'altezza del bacino, una gamba dopo l'altra. "
         "Busto dritto, braccia che accompagnano come nella corsa. Si contano tutte e due le gambe."),
         T("In piedi fermo un momento, poi parti con la corsa sul posto"),
         ("thigh_A", 10, 80, 0.7, T("Ginocchio in alto"), T("Porta il ginocchio più in alto, all'altezza del bacino")),
         [(C(T("Busto dritto"), "torso", None, 20, 15, high_tip=T("Busto dritto, non sederti indietro"),
             hl=("torso",)), "move")], reps=20, group=CALCETTO, gear="", alt=True),
    _rep("calciata", T("Calciata dietro"), "di lato",
         T("Corsa sul posto portando il tallone verso il gluteo, una gamba dopo l'altra. "
         "Il ginocchio resta puntato verso il basso. Si contano tutte e due le gambe."),
         T("In piedi fermo un momento, poi parti con le calciate"),
         ("knee_A", 165, 60, 0.7, T("Tallone al gluteo"), T("Porta il tallone più vicino al gluteo")),
         [(C(T("Ginocchio verso il basso"), "thigh_A", None, 35, 25,
             high_tip=T("Ginocchio verso il basso: la coscia resta verticale"), hl=("knee_A",)), "move")],
         reps=20, group=CALCETTO, gear="", alt=True),
    _rep("affondo_alt", T("Affondi alternati"), "di lato",
         T("Fai un passo lungo in avanti e scendi finché il ginocchio dietro si avvicina al pavimento, "
         "poi torna in piedi e cambia gamba. Busto dritto, ginocchio davanti sopra la caviglia."),
         T("In piedi, piedi uniti: fai il primo passo quando sei pronto"),
         ("knee_min", 165, 100, 0.75, T("Profondità"), T("Scendi di più, ginocchio dietro verso il pavimento")),
         [(C(T("Busto dritto"), "torso", None, 15, 15, high_tip=T("Busto dritto, non piegarti in avanti"),
             hl=("torso",)), "move")], reps=10, group=CALCETTO, gear=""),
    _ex("polpaccio", CALCETTO, T("Polpaccio al muro"), "di lato",
        T("Mani appoggiate al muro, un piede avanti con il ginocchio piegato, l'altra gamba indietro tesa "
        "con il tallone a terra. Spingi il bacino verso il muro: l'allungamento è nel polpaccio dietro."),
        [C(T("Gamba dietro tesa"), "knee_B", 165, None, 20, T("Stendi la gamba dietro, tallone a terra"), w=1.5,
           hl=("knee_B",)),
         C(T("Ginocchio davanti piegato"), "knee_A", 100, 165, 25, T("Non piegare così tanto il ginocchio davanti"),
           T("Piega il ginocchio davanti"), hl=("knee_A",)),
         C(T("Passo lungo"), "stance", 0.5, None, 0.3, T("Porta il piede dietro più lontano"), unit="%", hl=("ankles",)),
         C(T("Busto in linea"), "torso", None, 35, 20, high_tip=T("Busto in linea con la gamba dietro, non piegarti"),
           hl=("torso",))],
        asym=T("gamba davanti"), target=30),
    _ex("flessori", CALCETTO, T("Flessori dell'anca in ginocchio"), "di lato",
        T("Un ginocchio a terra e l'altro piede avanti, ginocchio sopra la caviglia. Busto dritto: "
        "porta il bacino in avanti finché senti allungare la parte davanti dell'anca dietro."),
        [C(T("Ginocchio davanti a 90°"), "knee_A", 75, 115, 25, T("Porta il piede davanti più avanti"),
           T("Piega di più il ginocchio davanti"), w=1.5, hl=("knee_A",)),
         C(T("Ginocchio dietro a terra"), "knee_B", None, 135, 30, high_tip=T("Appoggia il ginocchio dietro a terra"),
           hl=("knee_B",)),
         C(T("Bacino in avanti"), "hipang_B", 160, None, 25, T("Spingi il bacino in avanti, busto dritto"),
           hl=("hip_B",)),
         C(T("Busto dritto"), "torso", None, 15, 15, high_tip=T("Busto dritto sopra il bacino"), hl=("torso",))],
        asym=T("gamba davanti"), target=30),

    # ------------------------------------------------------------ shoulders, no equipment
    _ex("tenuta_t", SPALLE, T("Braccia a T"), T("di fronte"),
        T("In piedi, braccia tese aperte all'altezza delle spalle, palmi verso il basso. "
        "Spalle basse e scapole strette. Tieni senza far scendere le braccia."),
        [C(T("Braccia orizzontali"), "sh_dev", None, 12, 25,
           high_tip=T("Braccia all'altezza delle spalle, parallele al pavimento"), w=1.5, hl=("elbows", "wrists")),
         ELBOWS_STRAIGHT, TORSO_UP], target=40),
    _ex("tenuta_y", SPALLE, T("Braccia a Y"), T("di fronte"),
        T("In piedi, braccia tese in alto e aperte a Y, pollici verso il cielo. "
        "Non inarcare la schiena, spalle lontane dalle orecchie."),
        [C(T("Braccia a Y"), "sh_min", 130, 165, 30, T("Alza di più le braccia, a Y"),
           T("Apri un po' le braccia, a Y e non dritte in alto"), w=1.5, hl=("elbows", "wrists")),
         ELBOWS_STRAIGHT, TORSO_UP], target=30),
    _ex("plank", SPALLE, T("Plank"), FLOOR,
        T("A terra sulle mani (o sugli avambracci), spalle sopra i gomiti, corpo in linea dalla testa ai "
        "talloni. Addome e glutei contratti: il bacino non sale e non scende."),
        [C(T("Corpo in linea"), "line_max", 165, None, 25, T("Bacino in linea: né troppo alto né troppo basso"),
           w=1.5, hl=("hips",)),
         C(T("Spalle sopra i gomiti"), "upper_vert_min", None, 25, 25, high_tip=T("Porta le spalle sopra i gomiti"),
           hl=("elbows",)),
         C(T("Disteso verso terra"), "torso", 50, None, 20, T("Mettiti a terra in posizione di plank"), w=0.5,
           hl=("torso",)),
         C(T("Gambe tese"), "knee_max", 160, None, 25, T("Stendi le gambe"), w=0.5, hl=("knees",))], target=45),
    _rep("piegamenti", T("Piegamenti"), FLOOR,
         T("Mani a terra poco più larghe delle spalle, corpo in linea. Scendi col petto verso il pavimento "
         "piegando i gomiti, poi spingi su. Se è troppo difficile, appoggia le ginocchia."),
         T("In plank a braccia tese: scendi quando sei pronto"),
         ("elbow_A", 160, 100, 0.7, T("Profondità"), T("Scendi di più col petto verso il pavimento")),
         [(C(T("Corpo in linea"), "hipang_max", 155, None, 25, T("Corpo in linea: non alzare il bacino"),
             hl=("hips",)), "move")], reps=8, group=SPALLE, gear=""),

    # ------------------------------------------------------------ squats
    _rep("squat", T("Squat a corpo libero"), "di lato",
         T("Piedi larghi come le spalle, braccia avanti. Scendi portando indietro il bacino finché le cosce "
         "sono parallele al pavimento, poi risali spingendo sui talloni. Petto alto."),
         T("In piedi dritto, braccia avanti: scendi quando sei pronto"),
         ("knee_A", 165, 95, 0.75, T("Profondità"), T("Scendi un po' di più, cosce parallele al pavimento")),
         [(C(T("Petto alto"), "torso", None, 45, 20, high_tip=T("Tieni il petto alto, non cadere in avanti"),
             hl=("torso",)), "move")], reps=12, group=SQUAT, gear=""),
    _rep("squat_sumo", T("Squat sumo"), T("di fronte"),
         T("Piedi molto larghi, punte in fuori. Scendi con il busto dritto spingendo le ginocchia in fuori, "
         "nella direzione delle punte, poi risali."),
         T("In piedi a gambe larghe: scendi quando sei pronto"),
         ("knee_max", 165, 105, 0.75, T("Profondità"), T("Scendi di più, piega tutte e due le ginocchia")),
         [(C(T("Piedi larghi"), "stance", 1.0, None, 0.4, T("Allarga di più i piedi"), unit="%", hl=("ankles",)), "move"),
          (C(T("Busto dritto"), "torso", None, 15, 15, high_tip=T("Busto dritto, non piegarti in avanti"),
             hl=("torso",)), "move")], reps=12, group=SQUAT, gear=""),
    _ex("squat_tenuta", SQUAT, T("Squat in tenuta"), "di lato",
        T("Scendi in squat fino a cosce quasi parallele al pavimento e resta lì, braccia avanti, "
        "peso sui talloni, petto alto."),
        [C(T("Cosce parallele"), "knee_max", 80, 115, 25, T("Non scendere così tanto"),
           T("Scendi di più, cosce parallele al pavimento"), w=1.5, hl=("knees",)),
         C(T("Petto alto"), "torso", None, 45, 20, high_tip=T("Tieni il petto alto, non cadere in avanti"),
           hl=("torso",))], target=30),

    # ------------------------------------------------------------ on the floor
    _ex("ginocchio_petto", TERRA, T("Ginocchio al petto"), FLOOR,
        T("Sdraiato sulla schiena, porta un ginocchio verso il petto tenendolo con le mani. "
        "L'altra gamba resta distesa a terra, schiena e testa appoggiate."),
        [C(T("Ginocchio al petto"), "hipang_A", None, 70, 40, high_tip=T("Porta il ginocchio più vicino al petto"),
           w=1.5, hl=("knee_A",)),
         C(T("Altra gamba distesa"), "knee_B", 150, None, 30, T("Tieni l'altra gamba distesa a terra"), hl=("knee_B",)),
         LYING],
        asym=T("gamba piegata"), target=30),
    _ex("femorale_supino", TERRA, T("Femorale da sdraiato"), FLOOR,
        T("Sdraiato sulla schiena, alza una gamba tesa verso il soffitto. Se non arrivi con le mani "
        "aiutati con un asciugamano dietro al piede. L'altra gamba resta distesa a terra."),
        [C(T("Gamba alzata"), "thigh_A", 140, None, 40, T("Alza di più la gamba, verso la verticale"), w=1.5,
           hl=("knee_A",)),
         C(T("Gamba alzata tesa"), "knee_A", 150, None, 30, T("Stendi la gamba alzata"), hl=("knee_A",)),
         C(T("Altra gamba distesa"), "knee_B", 150, None, 30, T("Tieni l'altra gamba distesa a terra"), w=0.5,
           hl=("knee_B",)),
         LYING],
        asym=T("gamba alzata"), target=30),
    _ex("seduto_avanti", TERRA, T("Piegamento in avanti da seduto (Paschimottanasana)"), FLOOR,
        T("Seduto a terra con le gambe distese in avanti. Piegati dalle anche e porta le mani verso i piedi, "
        "fin dove arrivi senza dolore. Ginocchia morbide se serve: la sagoma segue te."),
        [C(T("Piegato in avanti"), "torso", 35, None, 25, T("Piegati di più in avanti dalle anche"), w=1.5,
           hl=("torso",)),
         C(T("Gambe distese"), "knee_max", 145, None, 30, T("Distendi le gambe in avanti"), hl=("knees",)),
         C(T("Seduto a terra"), "thigh_max", 65, None, 25, T("Siediti a terra con le gambe in avanti"), w=0.5,
           hl=("knees",))], target=40),
    _ex("bambino", TERRA, T("Posizione del bambino (Balasana)"), FLOOR,
        T("In ginocchio, siediti sui talloni e piega il busto in avanti fino a portare la fronte verso il "
        "pavimento. Braccia distese in avanti a terra, respira nella schiena."),
        [C(T("Seduto sui talloni"), "knee_max", None, 75, 35, high_tip=T("Siediti sui talloni"), w=1.5, hl=("knees",)),
         C(T("Fronte verso terra"), "torso", 95, None, 25, T("Porta il busto e la fronte verso il pavimento"),
           hl=("torso",)),
         C(T("Braccia avanti"), "sh_max", 125, None, 40, T("Allunga le braccia in avanti sul pavimento"), w=0.5,
           hl=("elbows",))], target=40),
    _ex("cane", TERRA, T("Cane a testa in giù (Adho Mukha Svanasana)"), FLOOR,
        T("Mani e piedi a terra, bacino spinto in alto e indietro: il corpo fa una V rovesciata. "
        "Braccia tese in linea con la schiena, talloni verso terra, ginocchia morbide se serve."),
        [C(T("Bacino in alto"), "torso", 115, None, 25, T("Spingi il bacino più in alto e indietro"), w=1.5,
           hl=("torso",)),
         C(T("Braccia in linea con la schiena"), "sh_max", 150, None, 35, T("Allunga le braccia in linea con la schiena"),
           hl=("elbows",)),
         C(T("Gambe tese"), "knee_max", 150, None, 30, T("Stendi di più le gambe, talloni verso terra"), hl=("knees",)),
         C(T("Braccia tese"), "elbow_max", 150, None, 30, T("Stendi le braccia"), w=0.5, hl=("elbows",))], target=30),
    _ex("cobra", TERRA, T("Cobra (Bhujangasana)"), FLOOR,
        T("A pancia in giù, mani a terra sotto le spalle. Spingi e solleva il petto, bacino e gambe "
        "restano appoggiati. Spalle basse, gomiti vicino ai fianchi, sguardo avanti."),
        [C(T("Petto sollevato"), "torso", 25, 65, 20, T("Solleva di più il petto"),
           T("Non inarcare troppo, abbassa un po' il petto"), w=1.5, hl=("torso",)),
         C(T("Gambe distese a terra"), "thigh_max", 70, None, 25, T("Tieni bacino e gambe appoggiati a terra"),
           hl=("knees",)),
         C(T("Gambe tese"), "knee_max", 150, None, 30, T("Distendi le gambe"), w=0.5, hl=("knees",))], target=20),
    _ex("ponte", TERRA, T("Ponte (Setu Bandhasana)"), FLOOR,
        T("Sdraiato sulla schiena, ginocchia piegate e piedi a terra vicini al bacino. Spingi sui talloni e "
        "solleva il bacino finché spalle, anche e ginocchia sono in linea. Spalle e testa restano a terra."),
        [C(T("Bacino in alto"), "hipang_max", 155, None, 30, T("Spingi il bacino più in alto"), w=1.5, hl=("hips",)),
         C(T("Ginocchia piegate"), "knee_max", 60, 125, 25, T("Allontana un po' i piedi dal bacino"),
           T("Avvicina i piedi al bacino"), hl=("knees",)),
         C(T("Spalle a terra"), "torso", 95, None, 15, T("Sdraiati con le spalle a terra e solleva il bacino"), w=0.5,
           hl=("torso",))], target=30),
]

CORPO_ROUTINES = [
    poses._routine("calcetto", T("Riscaldamento calcetto"),
                   T("Prima della partita: attivazione, corsa sul posto e allungamenti."),
                   [("jumping_jack", None), ("skip_alto", None), ("calciata", None), ("affondo_alt", None),
                    ("affondo_laterale", 15), ("quadricipite", 20), ("polpaccio", 20), ("flessori", 20)],
                   icon="ball"),
    poses._routine("spalle_forti", T("Spalle forti"),
                   T("Tenute a T e a Y in piedi, poi plank e piegamenti a terra."),
                   [("tenuta_t", None), ("tenuta_y", None), ("tenuta_t", 30), ("plank", None),
                    ("piegamenti", None), ("plank", 30)], icon="tee"),
    poses._routine("squat", T("Squat"),
                   T("Squat a corpo libero, sumo e in tenuta, due giri."),
                   _steps(("squat", None), ("squat_sumo", None), ("squat_tenuta", None), rounds=2), icon="kneel"),
    poses._routine("stretching_terra", T("Stretching a terra"),
                   T("Schiena, anche e gambe, sdraiato e seduto sul pavimento."),
                   [("ginocchio_petto", None), ("femorale_supino", None), ("seduto_avanti", None),
                    ("bambino", None), ("cobra", 15)], icon="lying"),
    poses._routine("yoga_terra", T("Yoga a terra"),
                   T("Bambino, cane a testa in giù, cobra e ponte, con calma."),
                   [("bambino", 30), ("cane", None), ("cobra", None), ("bambino", 20), ("ponte", None),
                    ("seduto_avanti", None)], icon="dog", tab="yoga"),
]

# lying, sitting or on hands and knees on the floor: measured against the floor marked in the app
for _e in CORPO_EXERCISES:
    _e["floor"] = _e["group"] == TERRA or _e["key"] in ("plank", "piegamenti")

# make the exercises and routines available to the rest of the app
for _e in CORPO_EXERCISES:
    poses.EXERCISES.append(_e)
    poses.BY_KEY[_e["key"]] = _e
    poses.TARGETS[_e["key"]] = _e["target"]
for _r in CORPO_ROUTINES:
    poses.ROUTINES.append(_r)
    poses.ROUTINE_BY_KEY[_r["key"]] = _r
