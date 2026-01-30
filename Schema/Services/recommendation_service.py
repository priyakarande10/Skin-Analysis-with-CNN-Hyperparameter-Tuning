from recommendations.recommendation_data import RECOMMENDATION_DATA
from recommendations.product_catalog import PRODUCT_CATALOG

def get_recommendation(condition: str, confidence: float):

    if confidence < 0.7:
        return None

    data = RECOMMENDATION_DATA.get(condition.lower())
    if not data:
        return None

    for item in data["items"]:
        item["products"] = [
            PRODUCT_CATALOG[pid]
            for pid in item.pop("product_ids", [])
            if pid in PRODUCT_CATALOG
        ]

    return data

