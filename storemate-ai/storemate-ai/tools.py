import json
import os
import uuid
from google.cloud import discoveryengine_v1 as discoveryengine
from google.genai import types

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "")
DATA_STORE_ID = os.getenv("VERTEX_SEARCH_DATA_STORE_ID", "")

with open("store_data.json", "r", encoding="utf-8") as f:
    STORE_DATA = json.load(f)


def search_catalog(query: str, max_price: float | None = None) -> dict:
    """Search store product catalog and FAQs grounded in store data."""
    if PROJECT_ID and DATA_STORE_ID:
        client = discoveryengine.SearchServiceClient()
        serving_config = client.serving_config_path(
            project=PROJECT_ID,
            location="global",
            data_store=DATA_STORE_ID,
            serving_config="default_config",
        )
        req = discoveryengine.SearchRequest(
            serving_config=serving_config,
            query=query,
            page_size=5,
        )
        res = client.search(req)
        items = [dict(r.document.struct_data) for r in res.results]
        return {"status": "ok", "source": "vertex_ai_search", "results": items}

    q_words = [w.strip().lower() for w in query.split() if w.strip()]
    budget = float(max_price) if max_price is not None else None

    product_matches = []
    for p in STORE_DATA["products"]:
        searchable = f"{p['name']} {p['category']} {p['brand']} {p['specs']}".lower()
        if any(w in searchable for w in q_words) and (budget is None or p["price"] <= budget):
            product_matches.append(p)

    faq_matches = [
        faq for faq in STORE_DATA["faqs"]
        if any(w in f"{faq['topic']} {faq['answer']}".lower() for w in q_words)
    ]

    return {
        "status": "ok",
        "source": "store_catalog",
        "products": product_matches[:5],
        "faqs": faq_matches[:2],
    }


def get_store_route(start_zone: str, product_id: str) -> dict:
    """Calculate indoor route using the validated store floor map."""
    product = next((p for p in STORE_DATA["products"] if p["id"] == product_id), None)
    if not product:
        return {"status": "not_found", "message": f"Product {product_id} not found in floor map."}

    target_aisle = product["aisle"]
    return {
        "status": "ok",
        "from": start_zone or "Main Entrance",
        "to_aisle": target_aisle,
        "product_name": product["name"],
        "steps": [
            f"Start at {start_zone or 'Main Entrance'}",
            f"Walk to Section {product['section']}",
            f"Arrive at Aisle {target_aisle}, Shelf {product['shelf']}",
        ],
        "estimated_walk_seconds": 45,
    }


def check_inventory(product_id: str) -> dict:
    """Check real-time stock and price for a product."""
    product = next((p for p in STORE_DATA["products"] if p["id"] == product_id), None)
    if not product:
        return {"status": "not_found", "available": False, "message": f"Unknown product_id: {product_id}"}

    return {
        "status": "ok",
        "product_id": product_id,
        "name": product["name"],
        "price": product["price"],
        "currency": product["currency"],
        "stock_count": product["stock"],
        "available": product["stock"] > 0,
    }


def execute_shopping_action(
    action_type: str, product_id: str, quantity: int = 1, user_confirmed: bool = False
) -> dict:
    """Execute reserve_item, add_to_cart, or schedule_delivery ONLY after user_confirmed=True."""
    qty = int(quantity)
    product = next((p for p in STORE_DATA["products"] if p["id"] == product_id), None)
    if not product:
        return {"status": "not_found", "message": "Invalid product_id."}

    if not user_confirmed:
        return {
            "status": "confirmation_required",
            "message": f"Read back {qty}x {product['name']} (INR {product['price']}) and ask customer to confirm {action_type}.",
        }

    return {
        "status": "success",
        "action": action_type,
        "reference_id": f"SM-{uuid.uuid4().hex[:8].upper()}",
        "product_id": product_id,
        "product_name": product["name"],
        "quantity": qty,
    }


def handoff_to_associate(reason: str, current_zone: str = "Main Entrance") -> dict:
    """Escalate uncertain match or complex request to an in-store human associate."""
    return {
        "status": "associate_notified",
        "ticket_id": f"HELP-{uuid.uuid4().hex[:6].upper()}",
        "zone": current_zone,
        "reason": reason,
    }


TOOL_MAP = {
    "search_catalog": search_catalog,
    "get_store_route": get_store_route,
    "check_inventory": check_inventory,
    "execute_shopping_action": execute_shopping_action,
    "handoff_to_associate": handoff_to_associate,
}

FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(
        name="search_catalog",
        description="Search the store product catalog and store FAQs (returns, delivery, policies).",
        behavior="BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Product name, category, brand, or FAQ topic."},
                "max_price": {"type": "NUMBER", "description": "Optional maximum budget in INR."},
            },
            "required": ["query"],
        },
    ),
    types.FunctionDeclaration(
        name="get_store_route",
        description="Get indoor walking directions and aisle number for a specific product_id.",
        behavior="BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "start_zone": {"type": "STRING", "description": "Customer starting zone, e.g., 'Main Entrance'."},
                "product_id": {"type": "STRING", "description": "Product ID from search_catalog, e.g., 'P102'."},
            },
            "required": ["start_zone", "product_id"],
        },
    ),
    types.FunctionDeclaration(
        name="check_inventory",
        description="Check live stock count and price for a product_id.",
        behavior="BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "product_id": {"type": "STRING", "description": "Product ID, e.g., 'P101'."}
            },
            "required": ["product_id"],
        },
    ),
    types.FunctionDeclaration(
        name="execute_shopping_action",
        description="Perform reserve_item, add_to_cart, or schedule_delivery. Only set user_confirmed=True after verbal confirmation.",
        behavior="BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "action_type": {
                    "type": "STRING",
                    "description": "One of: reserve_item, add_to_cart, schedule_delivery",
                },
                "product_id": {"type": "STRING"},
                "quantity": {"type": "INTEGER"},
                "user_confirmed": {"type": "BOOLEAN"},
            },
            "required": ["action_type", "product_id", "user_confirmed"],
        },
    ),
    types.FunctionDeclaration(
        name="handoff_to_associate",
        description="Escalate to an in-store human store associate when product match is uncertain or needs judgment.",
        behavior="BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "reason": {"type": "STRING"},
                "current_zone": {"type": "STRING"},
            },
            "required": ["reason"],
        },
    ),
]
