# from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification

# model = AutoModelForTokenClassification.from_pretrained("trained_ner_model2")
# tokenizer = AutoTokenizer.from_pretrained("trained_ner_model2")

# nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# text = "Як підключити інвертор Віктрон Quattro 3kVA (12-48)V до мережі?"
# text1 = "Хто в Києві з дилерів цікавиться інвертором Фроніус, акамулятором Віктрон і Хуавеєм?"
# results = nlp(text1)
# print(results)

from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification

model = AutoModelForTokenClassification.from_pretrained("full_trained_ner_model")
tokenizer = AutoTokenizer.from_pretrained("full_trained_ner_model")

nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

equipment_normalization = {
    "INVERTER": [
        # Ukrainian
        "інвертор", "інвертора", "інвертори", "інверторів", "інвертору", "інверторі", "інвертором", "інверт",
        # Russian
        "инвертор", "инвертора", "инверторы", "инверторов", "инвертору", "инверторе", "инвертором",
        # English
        "inverter", "inverters"
    ],
    "BATTERY": [
        # Ukrainian
        "акумулятор", "акумулятора", "акумулятори", "акумуляторів", "акумулятору", "акумуляторі", "акумулятором",
        # Russian
        "аккумулятор", "аккумулятора", "аккумуляторы", "аккумуляторов", "аккумулятору", "аккумуляторе", "аккумулятором",
        # English
        "battery", "batteries"
    ],
    "COMMUNICATION_HUB": [
        # Ukrainian
        "комунікаційний хаб", "комунікаційного хаба", "комунікаційні хаби", "комунікаційних хабів",
        # Russian
        "коммуникационный хаб", "коммуникационного хаба", "коммуникационные хабы", "коммуникационных хабов",
        # English
        "communication hub", "communication hubs"
    ],
    "ENERGY_STORAGE": [
        # Ukrainian
        "система зберігання енергії", "системи зберігання енергії", "системи енергозбереження",
        # Russian
        "система хранения энергии", "системы хранения энергии", "система энергосбережения",
        # English
        "energy storage", "energy storage solution"
    ],
    "DATA_LOGGER": [
        # Ukrainian
        "даталогер", "даталогера", "даталогери", "даталогерів",
        # Russian
        "даталоггер", "даталоггера", "даталоггеры", "даталоггеров",
        # English
        "data logger", "data loggers"
    ],
    "COMMUNICATION_BOX": [
        # Ukrainian
        "комунікаційна коробка", "комунікаційної коробки", "комунікаційні коробки", "комунікаційних коробок",
        # Russian
        "коммуникационная коробка", "коммуникационной коробки", "коммуникационные коробки", "коммуникационных коробок",
        # English
        "communication box", "communication boxes"
    ],
    "MONITORING_SYSTEM": [
        # Ukrainian
        "система моніторингу", "системи моніторингу",
        # Russian
        "система мониторинга", "системы мониторинга",
        # English
        "monitoring system", "monitoring systems"
    ],
    "ENERGY_METER": [
        # Ukrainian
        "енергомір", "енергоміра", "енергоміри", "енергомірів",
        # Russian
        "энергомер", "энергомера", "энергомеры", "энергомеров",
        # English
        "energy meter", "energy meters", "electricity meter", "electricity meters"
    ],
    "EV_CHARGER": [
        # Ukrainian
        "зарядний пристрій для електромобіля", "зарядні пристрої для електромобілів",
        # Russian
        "зарядное устройство для электромобиля", "зарядные устройства для электромобилей",
        # English
        "electric vehicle charger", "EV charger", "EV chargers"
    ],
    "ANTI_REFLEX_BOX": [
        # Ukrainian
        "анти-рефлюкс коробка", "анти-рефлюкс коробки",
        # Russian
        "анти-рефлюкс коробка", "анти-рефлюкс коробки",
        # English
        "anti-reflux box", "anti-reflux boxes"
    ],
    "SOLAR_ENERGY_SYSTEM": [
        # Ukrainian
        "сонячна енергетична система", "сонячні енергетичні системи", "сонячна система",
        # Russian
        "солнечная энергетическая система", "солнечные энергетические системы", "солнечная система",
        # English
        "solar energy system", "solar system", "photovoltaic system"
    ],
    "EXPORT_POWER_MANAGER": [
        # Ukrainian
        "менеджер експорту потужності", "менеджери експорту потужності",
        # Russian
        "менеджер экспорта мощности", "менеджеры экспорта мощности",
        # English
        "export power manager", "export power managers"
    ]
}

manufacturer_normalization = {
    "DEYE": ["deye", "DEYE", "ДЕЙ", "дейе"],
    "HUAWEI": ["huawei", "Huawei", "Хуавей", "Хуавеї", "Хуавеєм"],
    "DAQIN": ["daqin new energy tech", "daqin", "daqin energy", "Daqin New Energy Tech (Taizhou) Co., Ltd."],
    "DYNES": ["dyness", "Dyness", "Дайнес"],
    "ATMOSFERA": ["атмосфера", "Atmosfera", "Atmosphere"],
    "NINGBO_GINLONG": ["ningbo ginlong", "Ginlong", "Гінлонг", "Ningbo Ginlong Technologies Co., Ltd."],
    "SOLIS": ["solis", "Solis", "Соліс"],
    "FRONIUS": ["fronius", "Fronius", "Фроніус"],
    "LUXPOWER": ["luxpower", "LuxPower", "ЛюксПауер", "LuxPowe,r"],  # note typo in original list
    "VICTRON": ["victron", "Victron", "Віктрон"],
    "SOFAR": ["sofar", "Sofar", "Софар"],
    "PYLONTECH": ["pylontech", "PylonTech", "ПайлонТек"],
    "SUNGROW": ["sungrow", "Sungrow", "Сангров"]
}


def normalize_entities(results, equipment_dict, manufacturer_dict):
    normalized = []
    for ent in results:
        word = ent['word'].lower()
        norm_type = None
        norm_manu = None

        for canon, variants in equipment_dict.items():
            if any(word.startswith(v.lower()) for v in variants):
                norm_type = canon
                break

        for canon, variants in manufacturer_dict.items():
            if any(word.startswith(v.lower()) for v in variants):
                norm_manu = canon
                break

        normalized.append({
            "word": ent["word"],
            "entity_group": ent["entity_group"],
            "score": ent["score"],
            "normalized_type": norm_type if norm_type else None,
            "normalized_manufacturer": norm_manu if norm_manu else None
        })
    return normalized


# texts = [
#     "Як підключити інвертор Віктрон Quattro 3kVA (12-48)V до мережі?",
#     "Хто в Києві з дилерів цікавиться інвертором Фроніус, акамулятором Віктрон і Хуавеєм?"
# ]

texts = ["Як підключити інвертор Віктрон Quattro 3kVA (12-48)V до мережі?",
         "Чи можна на контролер SmartSolar MPPT 150/70-Tr підвісити 15 панелей Abi 320?",

"Чи є обмеження для під’єднання BYD LVS 4.0 до Victron MultiPlus-II 48/5000?",
"Підкажіть, який контролер ставити до акумуляторів BYD BPlus 2.5 у гібридній системі Quattro 48/10000?",

"Оптимізатор Tigo TS4-A-O UHD — чи підходить до панелі 560 Вт при послідовній напрузі 150 В?",

"Чи можна обмежити Luxpower SNA 6000 до 5 кВт, якщо поєднати з SNA 5000 на одну фазу?",

"PV-модуль JA Solar JAM72S30-555 — яка товщина рами 30  чи 35 мм?"]


# for text in texts:
#     results = nlp(text)
#     normalized_results = normalize_entities(results, equipment_normalization, manufacturer_normalization)    
#     print(normalized_results)
results = nlp(texts[0])
normalized_results = normalize_entities(results, equipment_normalization, manufacturer_normalization)    
print(normalized_results)