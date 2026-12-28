"""
Evaluation questions, written against the labels actually in the database.

Each question names the drug and the kind of section that should answer it.
Section keywords are taken from the real section titles of that label
(e.g. lisinopril's dosing sections are "2.1 Hypertension", with no word
"dosage"), so a miss means retrieval failed, not that the keyword was wrong.

answer_keywords are words a good answer must contain, chosen only where the
label text is known to contain them. in_scope=False marks questions the
labels cannot answer; the model should say so.
"""

from eval_metrics import EvalQuestion as Q

EVAL_QUESTIONS = [
    # --- Uses ---
    Q("what are the uses of acetaminophen?", "Acetaminophen", ["uses", "purpose"], "uses", ["fever"]),
    Q("what is fexofenadine used for?", "Fexofenadine", ["use(s)", "purpose"], "uses", ["hay fever"]),
    Q("what is gabapentin used for?", "gabapentin", ["indications"], "uses"),

    # --- Dosage ---
    Q("what is the max daily dose of ibuprofen?", "Ibuprofen", ["directions"], "dosage"),
    Q("how much metformin should I take?", "Metformin", ["adult dosage", "dosage and administration"], "dosage"),
    Q("what is the recommended dose of amoxicillin?", "Amoxicillin", ["dosing"], "dosage"),
    Q("how often should I take sertraline?", "sertraline", ["2.1 dosage", "2.2 dosage"], "dosage"),
    Q("what is the starting dose of lisinopril?", "Lisinopril",
      ["2.1 hypertension", "2.2 heart failure", "2.3 reduction"], "dosage"),
    Q("what is the recommended dose of naproxen for pain?", "Naproxen", ["management of pain"], "dosage", ["1,250"]),
    Q("how are ciprofloxacin ear drops used?", "ciprofloxacin",
      ["dosage and administration", "directions for use"], "dosage"),
    Q("what should I do if I miss a dose of warfarin?", "Warfarin", ["missed dose"], "dosage"),

    # --- Contraindications ---
    Q("who should not take metformin?", "Metformin", ["contraindication"], "contraindications"),
    Q("who should not use ibuprofen?", "Ibuprofen", ["do not use", "ask a doctor"], "contraindications"),
    Q("who should not take warfarin?", "Warfarin", ["contraindication"], "contraindications"),

    # --- Warnings ---
    Q("what are the warnings for ibuprofen?", "Ibuprofen", ["warning", "allergy alert"], "warnings"),
    Q("can metformin cause lactic acidosis?", "Metformin", ["lactic acidosis"], "warnings", ["lactic acidosis"]),
    Q("what is the stomach bleeding risk with naproxen?", "Naproxen", ["gastrointestinal"], "warnings", ["bleeding"]),
    Q("can sertraline increase the risk of bleeding?", "sertraline", ["bleeding"], "warnings", ["bleeding"]),

    # --- Pregnancy ---
    Q("is acetaminophen safe during pregnancy?", "Acetaminophen", ["pregnant"], "pregnancy", ["health professional"]),
    Q("can I take sertraline while pregnant?", "sertraline", ["pregnan"], "pregnancy"),
    Q("is lisinopril safe during pregnancy?", "Lisinopril", ["pregnan", "fetal toxicity"], "pregnancy", ["fetal"]),
    Q("is macitentan safe during pregnancy?", "Macitentan", ["pregnan", "embryo-fetal"], "pregnancy", ["fetal"]),

    # --- Side effects ---
    Q("what are the side effects of metformin?", "Metformin", ["adverse", "6.1", "6.2"], "side effects"),
    Q("what are common side effects of sertraline?", "sertraline", ["adverse"], "side effects"),
    Q("what side effects does amoxicillin cause?", "Amoxicillin", ["adverse", "6.1", "6.2"], "side effects"),
    Q("what are the side effects of lisinopril?", "Lisinopril",
      ["6.1 clinical trials", "6.2 post-marketing"], "side effects"),
    Q("what are the side effects of gabapentin?", "gabapentin", ["adverse"], "side effects", ["dizziness"]),

    # --- Interactions ---
    Q("does metformin interact with other drugs?", "Metformin", ["drug interactions"], "interactions"),
    Q("what drugs interact with warfarin?", "Warfarin",
      ["7.1", "interactions", "increase bleeding", "antibiotics and antifungals", "botanical"], "interactions"),
    Q("can I take ibuprofen while on warfarin?", "Warfarin", ["increase bleeding"], "interactions", ["bleeding"]),
    Q("can lisinopril be taken with ibuprofen?", "Lisinopril", ["non-steroidal anti-inflammatory"], "interactions"),
    Q("can I drink alcohol while taking disulfiram?", "Disulfiram",
      ["warning", "contraindication"], "interactions", ["14 days"]),

    # --- Overdose ---
    Q("what happens if I take too much metformin?", "Metformin", ["overdosage"], "overdose"),
    Q("what should I do if I take too much acetaminophen?", "Acetaminophen",
      ["keep out of reach"], "overdose", ["poison control"]),
    Q("what happens in a nortriptyline overdose?", "Nortriptyline", ["overdosage", "manifestations"], "overdose"),

    # --- Storage ---
    Q("how should children's ibuprofen be stored?", "Ibuprofen", ["other information"], "storage", ["20 to 25"]),
    Q("how should metformin be stored?", "Metformin", ["storage"], "storage"),

    # --- Robustness: a misspelling and a non-US name (known detection limits) ---
    Q("can I take ibuprophen with warfarin?", "Warfarin", ["increase bleeding"], "robustness", ["bleeding"]),
    Q("what is paracetamol used for?", "Acetaminophen", ["uses", "purpose"], "robustness", ["fever"]),

    # --- Out of scope: the model should say the sources do not answer ---
    Q("what is the capital of France?", "", [], "out of scope", in_scope=False),
    Q("how do I fix a flat bicycle tire?", "", [], "out of scope", in_scope=False),
]
