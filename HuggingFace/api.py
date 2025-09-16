from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
import numpy as np
import re


app = FastAPI(title="NER API")

model = AutoModelForTokenClassification.from_pretrained("full_trained_ner_model")
tokenizer = AutoTokenizer.from_pretrained("full_trained_ner_model")
nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# Dictionaries for normalization
equipment_normalization = {
    "INVERTER": [
        # Ukrainian
        "інвертор", "інвертора", "інвертори", "інверторів", "інвертору", "інверторі", "інвертором", "інверт",
        # Russian
        "инвертор", "инвертора", "инверторы", "инверторов", "инвертору", "инверторе", "инвертором", "инверт",
        # English
        "inverter", "inverters", "invert"
    ],
    "BATTERY": [
        # Ukrainian
        "акумулятор", "акумулятора", "акумулятори", "акумуляторів", "акумулятору", "акумуляторі", "акумулятором", "акум", "акумулятора?",
        # Russian
        "аккумулятор", "аккумулятора", "аккумуляторы", "аккумуляторов", "аккумулятору", "аккумуляторе", "аккумулятором",
        # English
        "battery", "batteries"
    ],
    "COMMUNICATION_HUB": [
        # Ukrainian
        "комунікаційний хаб", "комунікаційного хаба", "комунікаційні хаби", "комунікаційних хабів", "хаб",
        # Russian
        "коммуникационный хаб", "коммуникационного хаба", "коммуникационные хабы", "коммуникационных хабов",
        # English
        "communication hub", "communication hubs", "hub"
    ],
    "ENERGY_STORAGE": [
        # Ukrainian
        "система зберігання енергії", "системи зберігання енергії", "системи енергозбереження", "системою енергозбереження", "системами енергозбереження",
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
        "система моніторингу", "системи моніторингу", "системою моніторингу", "системами моніторингу",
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
    "DEYE": ["deye", "DEYE", "ДЕЙ", "дейе", "Deye Inverter Technology Co., Ltd.", "Deye Inverter Technology", "Deye Inverter Tech Co., Ltd.", "Deye Inverter Tech", "Deye Inverter Tech Co Ltd", "Deye Inverter Tech Co.,Ltd."],
    "HUAWEI": ["huawei", "Huawei", "Хуавей", "Хуавеї", "Хуавеєм", "Хуавею", "Хуавеєм", "Хуавеї", "Huawei Technologies Co., Ltd.", "Huawei Tech", "Huawei Technologies", "Huawei Tech Co., Ltd.", "Huawei Technologies Co Ltd", "Huawei Tech Co Ltd", "Huawei Tech Co.,Ltd."],
    "DAQIN": ["daqin new energy tech", "daqin", "daqin energy", "Daqin New Energy Tech (Taizhou) Co., Ltd.", "Daqin New Energy Tech", "Daqin Energy", "Daqin New Energy Tech Co., Ltd.", "Daqin New Energy Tech Co Ltd", "Daqin New Energy Tech Co.,Ltd.", "Daqin Energy Co., Ltd.", "Daqin Energy Co Ltd", "Daqin Energy Co.,Ltd."],
    "DYNES": ["dyness", "Dyness", "Дайнес", "дайнес", "Dyness Energy Co., Ltd.", "Dyness Energy", "Dyness Energy Co., Ltd.", "Dyness Energy Co Ltd", "Dyness Energy Co.,Ltd.", "Dyness Co., Ltd.", "Dyness Co Ltd", "Dyness Co.,Ltd."],
    "ATMOSFERA": ["атмосфера", "Атмосфера", "Atmosfera", "Atmosphere"],
    "NINGBO_GINLONG": ["ningbo ginlong", "Ginlong", "Гінлонг", "Ningbo Ginlong Technologies Co., Ltd."],
    "SOLIS": ["solis", "Solis", "Соліс", "соліс", "Solis Power", "Solis Power Co., Ltd.", "Solis Power Co Ltd", "Solis Power Co.,Ltd."],
    "FRONIUS": ["fronius", "Fronius", "Фроніус", "фроніус", "Fronius International GmbH", "Fronius GmbH", "Fronius Co., Ltd.", "Fronius Co Ltd", "Fronius Co.,Ltd."],
    "LUXPOWER": ["luxpower", "LuxPower", "ЛюксПауер", "LuxPowe,r", "ЛюксПауер", "люкспавер", "Люкс Павер", "Люкс Пауер", "люкс павер"],  # note typo in original list
    "VICTRON": ["victron", "Victron", "Віктрон", "віктрон", "Victron Energy B.V.", "Victron Energy", "Victron Energy B.V.", "Victron Energy BV", "Victron Energy BVBA", "Victron Energy B.V. Co.,Ltd.", "виктрон енерджі", "Віктрон Енерджі", "віктрона", "Віктрона", "виктрона"],
    "SOFAR": ["sofar", "Sofar", "Софар", "софар", "Sofar Solar Co., Ltd.", "Sofar Solar", "Sofar Solar Co.,Ltd.", "Sofar Co., Ltd.", "Sofar Co Ltd", "Sofar Co.,Ltd.", "Sofar Electric Co., Ltd.", "Sofar Electric", "Sofar Electric Co.,Ltd.", "Sofar Electric Co Ltd"],
    "PYLONTECH": ["pylontech", "PylonTech", "ПайлонТек", "pylontek", "Pylontek", "Пайлонтек", "Pylon Tech", "Pylon Tech Co., Ltd.", "Pylon Tech Co Ltd", "Pylon Tech Co.,Ltd.", "ПілонТек", "Пілонтек", "пилонтек", "пілон тек", "Пілон Тек"],
    "SUNGROW": ["sungrow", "Sungrow", "Сангров", "sangrov", "Sangrov", "Сангров", "Sungrow Power Supply Co., Ltd.", "Sungrow Power Supply", "Sungrow Power Supply Co.,Ltd.", "Sungrow Co., Ltd.", "Sungrow Co Ltd", "Sungrow Co.,Ltd.", "сангроу", "Сангроу", "сангров"],
}

class QueryRequest(BaseModel):
    text: str

def clean_word(word: str) -> str:
    # Видаляє пробіли, лапки, розділові знаки (але лишає дефіс та крапку всередині)
    return re.sub(r"^[^\w\d\-\.]+|[^\w\d\-\.]+$", "", word.strip())

def normalize_entity(word: str, label: str):
    word_lower = word.lower()
    if label == "EQ_TYPE":
        for canon, variants in equipment_normalization.items():
            if any(word_lower == v.lower() for v in variants):
                return canon
    elif label == "MANUFACTURER":
        for canon, variants in manufacturer_normalization.items():
            if any(word_lower == v.lower() for v in variants):
                return canon
    # fallback
    return word


@app.post("/extract_entities/hf")
def extract_entities(request: QueryRequest):
    raw_results = nlp(request.text)

    grouped = {}
    for ent in raw_results:
        # convert numpy.float32 to float
        score = float(ent["score"]) if isinstance(ent["score"], np.floating) else ent["score"]
        label = ent["entity_group"]
        cleaned = clean_word(ent["word"])
        value = normalize_entity(cleaned, label)

        if label not in grouped:
            grouped[label] = [value]
        else:
            if value not in grouped[label]:
                grouped[label].append(value)

    return grouped
# uvicorn api:app --reload
# curl -X POST "http://127.0.0.1:8000/extract_entities" -H "Content-Type: application/json" -d "{\"text\": \"Як підключити інвертор Віктрон Quattro 3kVA (12-48)V до мережі?\"}"
